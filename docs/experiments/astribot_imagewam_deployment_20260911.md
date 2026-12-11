# Astribot 四任务 ImageWAM / 2D+3D 部署准备（2026-09-11）

## 结论与边界

已补齐独立的模型适配、WebSocket 服务入口、四任务机器人配置和单 episode 控制入口。两种方法使用同一部署链路，仅选择各自实际训练 run / checkpoint；GeoEffect 的 teacher、mask 和 effect 辅助 head 不进入推理图。

本轮只执行 CPU 回归、记录样本提取、checkpoint 元数据和非 root 权限检查。**没有启动 GPU 推理服务、ROS、SDK 实例或机器人动作，也没有启动或修改训练/评测任务。代码准备完成不等于真机闭环已经验收。**

## 接口和训练对齐

| 项目 | 新入口的约定 |
|---|---|
| 状态 | 完整 34D；不裁成 31D，不丢底盘 |
| 动作 | 16 × 34；训练采样频率 30 Hz |
| 图像 | 原始 HWC uint8 RGB，头部/左腕/右腕；客户端不 resize |
| 模型图像 | 复用训练 `compose_rgb`：288 × 320，头部在上、双腕在下，保持纵横比填充 |
| 归一化 | 该 run 自己的 `assets/dataset_stats.json`，复用 `BasketballProcessor` |
| 文本 | 原训练指令及模板，该 run 自己的 Qwen512 cache；不在线加载文本编码器 |
| 动作生成 | `infer_action`，10 个 denoising steps；不生成未来视频，不启用 RTC prefix |
| 解码锚点 | 产生该 chunk 的原始观测 state；不是收到结果时更新后的 state |
| 相对动作 | 平移/底盘 delta 和相对旋转由训练 processor 还原；夹爪、头部保留训练定义 |
| SDK | 34D row-6D rotation → xyzw quaternion，按七个部件调用 `set_different_type_command(..., control_way='direct', use_wbc=True)` |
| checkpoint | 默认固定 `step_030000.pt`；不存在即拒绝，不自动选 latest/best/25k |
| 代码 | 服务固定导入所选 run 的 `code/src`；不使用其他 run 的模型实现 |

状态顺序为 torso(9)、left arm(9)、left gripper(1)、right arm(9)、right gripper(1)、head(2)、chassis(3)。旋转为矩阵前两行，不是前两列。所有维度、shape、有限值和指令归属都会检查。

## 新增文件与隔离范围

- 主项目 `scripts/deployment/astribot_imagewam_policy.py`：读取实际 run、CPU 预检、训练一致的输入和动作还原。
- 主项目 `scripts/deployment/astribot_imagewam_server.py`：sender/receiver 角色协议，复用现有 NumPy wire codec；动作与观测时间戳作为同一消息返回。
- 主项目 `scripts/flux2/run_astribot_imagewam_server.sh`：默认只预检。
- `vla_server/scripts/infer/serve_imagewam.py`：新的专用入口，不走 pi0 的 AutoModel loader。
- `astribot_eval/config/imagewam_{common,basketball,fold_towel,penholder,pack_gift}.py`：独立配置。
- `astribot_eval/script/imagewam_contract.py`：纯 CPU 状态和 SDK 命令约定。
- `astribot_eval/script/imagewam_robot.py`、`astribot_eval/run_imagewam.sh`：显式解锁后单 episode 执行。
- 主项目 `scripts/deployment/prepare_astribot_deployment_observation.py`、`tests/test_astribot_deployment.py`：离线样本准备和回归测试。

现有 pi0/pi05 服务、机器人 `config.py`、`run.sh`、`stop.sh`、相机/控制基类、SDK 源码均未修改。新入口没有执行全局 SHM 清理或 `pkill`。旧控制基类的初始化/回放接口问题在新子类中覆盖修正，不改变旧任务。

## 四任务选择

| profile | 固定指令 | 预热观测文件 |
|---|---|---|
| `basketball` | `put the toy basketball in toy basket frame` | `basketball_observation.npz` |
| `fold_towel` | `fold towel` | `fold_towel_observation.npz` |
| `penholder` | `clean the pens on the table` 或 `put the brushes and pens into the good luck pen holder` | `penholder_observation.npz` |
| `pack_gift` | `Pack the gift to gift box` | `pack_gift_observation.npz` |

样本位于 `artifacts/deployment/astribot_imagewam_20260911/`，分别来自固定验证集 episode/frame：篮球 0/65、毛巾 3/72、笔 0/101、礼物 18/83。NPZ 记录源 root、episode、frame；只含真实观测，不含模型预测或成功率结果。服务启动预热不会把这些观测对应的输出发给机器人。

收纳笔默认第一条指令；机器人端可用 `ASTRIBOT_TASK_PROMPT` 选择第二条。服务仅接受所选任务训练时已有的缓存指令。每个任务都必须指定该任务自己的完整 run，不得只换 prompt、复用其他任务的归一化统计。

## GPU 服务端命令（已准备，未执行 serve）

在现有模型 Python 3.11 环境运行。以下篮球示例的默认正式 checkpoint 当前尚未生成，因此默认预检会明确报告 missing checkpoint。

```bash
DEPLOY_REPO=/data/user/mask3dimagewam/maskimagewam
DEPLOY_RUN=/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r2

bash "$DEPLOY_REPO/scripts/flux2/run_astribot_imagewam_server.sh" preflight \
  --run-dir "$DEPLOY_RUN" --profile basketball
```

收到明确启动指令、30k checkpoint 就绪并确认 GPU 可用后，才执行：

```bash
CUDA_VISIBLE_DEVICES=0 bash "$DEPLOY_REPO/scripts/flux2/run_astribot_imagewam_server.sh" serve \
  --run-dir "$DEPLOY_RUN" --profile basketball \
  --host 0.0.0.0 --port 8016 \
  --warmup-observation "$DEPLOY_REPO/artifacts/deployment/astribot_imagewam_20260911/basketball_observation.npz"
```

默认监听地址是 `127.0.0.1`。跨机器需显式绑定并限制到可信机器人网络；此局域网服务未实现认证/TLS，不应暴露公网。服务会先实际加载模型并用录制观测预热两次，成功后才开放端口。

2D+3D 使用同一命令，替换为**该任务实际的 GeoEffect run**。配置检查要求 full 2D+3D，而不是其他 ablation。`--checkpoint` 只允许显式选择同一 run 的 weights 文件；这是离线检查/后续经批准选择的入口，不是自动 fallback。

跨机器部署必须携带 run 的 `config.yaml`、`code/src`、固定 checkpoint、`assets/dataset_stats.json`、`assets/preparation_summary.json`、`assets/qwen512`，以及配置引用的 FLUX/VAE 资源与运行依赖。当前按既有绝对路径读取，不自动重写训练配置或拷贝 SDK。

## 机器人端命令与执行门槛

机器人端与 GPU 模型服务**分环境运行**。所提供 SDK 对应 ROS1 / Noetic / Python 3.8；不要把模型 Python 3.11 环境直接拿来启动机器人。审计提取目录 `sdk_audit_20260906_OEy4w5/astribot_sdk` 不是已安装、验收完的完整运行环境，其上层目录也存在访问限制；本轮未放宽 SDK 目录权限。

在真实机器上 source 已安装的 Noetic 和机器人工作空间环境后：

```bash
export ASTRIBOT_PYTHON=/path/to/robot/python3.8
export ASTRIBOT_SDK_ROOT=/path/to/installed/astribot_sdk
export ASTRIBOT_INITIAL_POSE=/path/to/reviewed/basketball_initial_pose.parquet
export IMAGEWAM_SERVER_HOST=GPU_SERVER_IP
export IMAGEWAM_SERVER_PORT=8016
export ASTRIBOT_STATE_SOURCE=measured

bash /path/to/astribot_eval/run_imagewam.sh preflight basketball
```

以上路径/IP 是现场替换项。初始位姿支持 Parquet/HDF5 的 `joints_dict.joints_position_command`，或有限的 25D NPY；使用首行。必须是现场核对过的该任务初始姿态，不能把任意轨迹首帧自动当作安全复位姿态。预检只核对环境、文件存在性及共享内存冲突，不实例化 SDK，也不证明 ROS 消息包、驱动或机器人在线。

**状态来源需要采集负责人确认后才能解锁。** 默认 `measured` 使用所有部件的 current state；`desired_wbc` 使用 WBC desired pose 和 desired joints。已有转换工具存在以 action 替代 state 的可选分支，因此不能只凭字段名就保证源采集时的 measured/desired provenance。新代码不再使用旧入口混合不同来源的模糊 `state_type='current'`。

确认状态来源、相机画面、控制空间、初始位姿和物理急停后，现场操作者才执行：

```bash
bash /path/to/astribot_eval/run_imagewam.sh run basketball \
  --arm --confirm-state-source
```

这是机器人运动命令，不是平台训练提交命令。它会申请 SDK 控制权并初始化相机，然后要求两次人工 Enter：第一次允许移动到已审阅初始位姿，第二次允许模型控制。默认只跑单个 episode，不自动开始下一次，不自动回放回到起点。初始关节移动沿用已有接口，跳过底盘复位，持续 5 秒。

## 时序、停止与未验收项

- 首次有人监督联调配置 `speed_rate=0.25`、控制循环 100 Hz；训练 action 是 30 Hz，两者不同。RTG 沿用现有轨迹插值、平滑和内置范围处理。这不是已经验证安全的速度，也不是论文评测速度。
- 网络返回的 chunk 必须为有限 16×34；夹爪需在 SDK 0..100 范围、旋转不得退化，否则停止该 episode，不默默补零/裁维。
- 服务计算等待超过 0.5 秒拒绝输出。机器人按自身单调时钟检查 action 对应原观测的总年龄，接收时及 SDK 下发前均要求不超过 0.5 秒。服务端和机器人端不直接比较不同机器的时钟。
- 队列只取最新收到的轨迹；没有新动作、接收器退出、服务异常或超时触发退出及 `sdk.stop_robot()`，需要人工重新启动。停止异常会提示使用物理急停。它不是独立的硬件 watchdog 或安全认证。
- 新监督进程只停止自己创建的进程组；如发现既有 controller 的命名共享内存，拒绝启动，**不清除别人任务的 SHM**。
- 相机复用现有驱动和回调，不假设新的标定或人为添加图像延时。相机真实曝光时间、三相机/状态同步误差及共享状态快照一致性尚未在设备上测定，当前沿用既有非历史同步模式；观测时间戳是发送侧时间，不声称是硬件曝光时刻。
- 未实测实际 checkpoint 的 GPU 显存、闭环推理时延和机器人执行效果。CPU RTG 测试不能代替 ROS1/Python3.8 原生扩展、驱动和现场环境验收。
- 第一次现场联调应先在不下发动作的条件下核对图像顺序、RGB、state 单位/坐标系、关节/夹爪符号和服务输出；随后在清空工作区、操作者守候急停的条件下小范围验证。当前不提供“无需现场确认即可安全无人执行”的承诺。
- teacher 的 3D 标定是否通过不影响 action-only 运行时接口是否可连接；它仍影响训练监督可信度和模型表现，不能据此宣称真实任务成功。

## CPU 回归和权限证据

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q \
  tests/test_astribot_deployment.py tests/test_astribot_basketball.py -p no:cacheprovider
```

覆盖训练图像处理和归一化、固定 state anchor 还原、SO(3)/SDK 部件顺序、错误 31D/32-step/NaN/Inf 拒绝、过期与重置输出丢弃、角色消息序列化到模拟 SDK 的端到端链路、四任务实际录制观测及 CPU RTG 生成/采样/pickle、Python3.8 语法、无 arm 拒绝和固定 checkpoint 规则。固定输出/真实记录的动作只用于编码回归，**不是模型预测质量或真机成功率**。

测试记录位于 `artifacts/deployment/astribot_imagewam_20260911/cpu_tests.xml`。2026-09-11 最终 **45 passed in 7.85s**，包括“控制侧排队后再次查过期”回归。

两个新增 bash 权限 755，新增 Python/config 为 644。`nobody` 用户读取篮球 25k 的 checkpoint 元数据、该 run 的统计和 Qwen cache 的预检通过；这是显式 25k 只读审计，未启动其 GPU 推理，也未改变默认 30k 选择。机器人侧 `nobody` 可以运行预检，并按预期因当前不是 Python3.8/Noetic、未指定完整 SDK 和已审阅初始位姿而返回阻塞；不是新 bash 文件权限错误。

## 2026-09-18 输出约束更新

以下是对上文 9 月 11 日准备状态的增量更新。模型输入、权重、归一化与解码锚点不变；ImageWAM / EffectWAM 共用相同后处理：

1. 反归一化后，仅夹爪绝对指令 `[18,28]` 限幅到 `[0,100]`。NaN/Inf 仍拒绝，不通过限幅掩盖。
2. 仅躯干位置 `y`（34D 中从 0 编号的第 1 维）沿横向投影到 SDK 的 S1 运动平面：`y=(d-nx*x-nz*z)/ny`。`n=[-3.6732051032495328e-6,0.9999999999932536,1.349240164039145e-11]`，`d=-1.2663345315228267e-6`，单位米，坐标系 chassis。系数来自已下载 SDK 的 torso URDF 和基座/tool 变换，不是从评测结果拟合。

躯干 x/z 和旋转、双臂、头部、底盘不受本次横向投影影响，完整真实 34D 状态仍送入模型；这不是固定躯干，也不是将躯干 9 维清零。服务预检输出会记录后处理规则。机器人端原有严格指令检查没有放宽。

CPU 测试独立解析 SDK 模型并验证 128 个关节组合的正运动学；另对已有 200 条验证轨迹、两方法全部 121,918 个预测动作段检查投影及其他维度不变。原始预测和历史指标不覆盖。结果见 `artifacts/astribot_open_loop/20260918_torso_lateral_full_r1/`，复算脚本为 `scripts/analysis/recheck_astribot_torso_plane_20260918.py`。

该输出约束只消除已确认的横向位置自由度错误，不修正剩余小幅躯干姿态约束偏差，不构成完整 IK、碰撞、RTG 或真实 WBC 验收。现场模型/坐标系/tool 约定仍须匹配。此轮仅 CPU 离线验证，未启动或重启任何模型服务、训练、GPU 评测或机器人。
