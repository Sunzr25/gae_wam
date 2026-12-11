# E0 / E1 / I1：6k 开发集评测与共享场景

2026-09-18更新：原三组因fixed-panel任务元数据初始化缺失退出。已保留结果并准备[剩余评测入口](robotwin_h_dev_recovery_20260918.md)，不要重提下方的旧全量入口。

2026-09-17。只用于新一轮 clean-only HPO，不覆盖或并入历史主表。

## 协议

- 精确选择 `*-seed42-sched30000-stop6000-r1/checkpoints/weights/step_006000.pt`，同时要求训练的 `completion.json`。没有权重时明确报错，不等待 GPU、不替换旧模型。
- 全 50 任务，clean/random 各 10 episodes/task：每个模型 500+500=1,000。是开发集，不是官方每条件 5,000 次完整评测。
- 复用已有冻结正式 evaluator：action-only，BF16，Qwen128，action horizon16 / replan16 / denoise10，compact288×256，原归一化、相机和停止条件；不开 teacher、mask 或几何 head。
- 共享场景和 unseen 指令只经官方 expert 筛选，不读取任何策略输出。clean 从 6100000、random 从 7100000 依次检查，每任务最多400候选取前10个通过者；instruction_seed=42，额外 setup replay=0。与 evaluation seed=42 分别记录。
- 相比旧的逐策略 expert admission，这里使用已存在的 frozen-manifest 评测路径；后续不重新筛选场景。固定场景初始化异常直接报错，不能静默补 seed。相同 seed/指令不等于已验证初始 RGB 逐像素一致。
- 100个 task×condition 作业共享动态队列；8卡、每卡1进程。只改变调度，不改变推理；先派超时上限较长的任务，clean/random 无阶段屏障。无自动重试。
- 输出只写全新目录。汇总核对每条 seed/指令、manifest receipt、checkpoint、完整分母和成功数。未完成不能生成冒充完整结果的分数。

## 前置清单：已提交占卡队列

任务 ID：`20260917T122652073198Z__robotwin-h-dev-shared-seeds-20260917__af01`。

运行目录：

`/data/user/mask3dimagewam/runs/robotwin-h-dev-eval-20260917/shared-seeds-v1/`

最终输出 `clean.json`、`random.json`、`completion.json`；过程中看 `ledger.json` 和 `logs/`。调用冻结源码中的官方 expert selector；不训练、不加载策略模型，也不启动 E0/E1/I1 模型评测。

本轮启动前，占卡队列为空。旧 E0 已于 06:52:06 UTC 取消，新版 E0 为用户独立平台作业。本轮没有停止训练，也没有删除训练结果。

## 平台命令（清单及对应训练完成后提交）

每条独立申请8卡；命令必须完整放在一行，不把目录与文件名拆成两条命令。

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_e0_dev10_8gpu_20260917.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_e1_dev10_8gpu_20260917.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_i1_dev10_8gpu_20260917.sh
```

每条末尾加 `preflight` 是仅 CPU 的前置检查。尚未满足前置条件时输出 `ready:false` 和 blockers；此时不是可正式评测的认证。

正式输出为上述父目录下独立的 `e0-eval-*` / `e1-eval-*` / `i1-eval-*`，含 evaluation packet、queue ledger、逐任务日志与最终 `evaluation/summary/`。

## 环境、权限与验证

启动脚本755、共享输出父目录1777、新运行目录755、文件默认644；实际以UID/GID65534跑过前置检查。各进程缓存独立放 `/tmp`，不写历史环境或其他作业缓存。

占卡机 A800 的 NVIDIA driver550.90.07 已有冻结 Vulkan runtime，专家生成已实际通过。平台 H 卡节点出现 driver565.57.01 后，增加独立匹配运行库，见下方修复记录。启动作业仍不安装依赖或下载文件；未知驱动版本继续明确报错，不能仅凭 CPU 测试声称所有节点的渲染均已认证。

CPU 回归命令：

```bash
cd /data/user/mask3dimagewam/maskimagewam
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_robotwin_h_dev_eval_20260917.py tests/test_robotwin_h_tuning_20260917.py tests/test_robotwin_eval_seed_manifest.py -p no:cacheprovider
```

测试含真实冻结 manifest consumer、100作业覆盖、固定推理参数、最终6k选择、未完成前置阻止运行、清单格式、场景/指令漂移、汇总缺失拒绝，以及使用小型合成 checkpoint 的三方法 CPU 组包。测试 fixture 不属于真实评测素材或正式清单。

本轮只启动共享清单专家生成；三方法实际模型推理速度、内存及新开发集成绩尚未测量。

## 2026-09-17：H 卡节点 driver565.57.01 修复

失败实例 `i1-eval-HfXfaUsN` 已通过真实 checkpoint 和场景清单检查，随后因为启动器只查找旧冻结包中的 runtime565.57.01 而退出；没有 queue ledger 或 rollout 成绩。保留该失败目录，不覆盖。

新增目录 `artifacts/runtime/robotwin-h-dev/565.57.01/`。从 [NVIDIA 官方565.57.01归档](https://developer.download.nvidia.com/compute/nvidia-driver/redist/nvidia_driver/linux-x86_64/)提取对应 x86_64 图形用户态库，沿用原 SAPIEN Vulkan loader 和 vendor-neutral GLVND。不安装系统驱动、不包含 libcuda、kernel modules 或 firmware。准备工具 `scripts/setup/package_robotwin_h_dev_vulkan_565_20260917.py` 仅离线解包，拒绝覆盖已有目录。

三方法共用启动器现在优先查原冻结 runtime；若没有该版本，则查上述独立目录。运行前以节点实际驱动验证 manifest 版本和库完整性，再写私有 ICD 配置。不能用550库冒充565库。550原目录保持不变。

CPU测试覆盖两版本选择、未知版本拒绝、伪标版本拒绝、私有路径改写；这些测试模拟设备查询，不等同于565节点 GPU渲染实测。本机实际驱动550.90.07，不能在本机认证565的真实渲染；需在用户重提交的565节点上完成运行检验。不会自动重提模型评测或改任何推理设置。

实际验证结果（2026-09-17 14:16 UTC）：

- 完整CPU回归：65 passed；Bash语法检查通过。
- 以UID/GID65534验证真实565运行库：13个ELF均为x86_64、manifest完整性通过，`ldd`无缺失依赖；旧550运行库亦通过原manifest校验。
- 新565运行库约197 MiB，文件644、目录755；三条启动脚本仍755。没有安装系统驱动或复制libcuda。
- E1与I1实际checkpoint/config/shared panel的非root CPU preflight均为 `ready:true`。对应预检目录分别为 `e1-preflight-vl33y7cn`、`i1-preflight-7woLoW4A`（位于评测输出父目录）。
- E0预检目录 `e0-preflight-hDpuXm2x` 为 `ready:false`：尚缺最终step006000权重和completion.json，与Vulkan无关；不能替换为中间或旧模型。
- 失败I1目录、历史统计、训练和共享场景清单均未改动。本轮没有新GPU任务、策略推理或rollout。

重提交仍使用上面原三条 bash 命令，输出另建新目录。增加的CPU回归：

```bash
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_robotwin_h_dev_runtime_20260917.py -p no:cacheprovider
```

## 2026-09-17：cuRobo 的 A800-only CUDA 扩展修复

第二个失败实例 `i1-eval-XC0Qnoik`：565 Vulkan校验成功，子日志出现 `Render Well`，8个进程均已加载step006000权重且MoT参数missing/unexpected keys均为0。随后全部在机器人 `setup_demo -> CuroboPlanner -> kinematics_fused_cu.forward` 报 `CUDA error: no kernel image is available for execution on the device`。8个worker技术失败，92个任务/条件未启动，已完成episode记录和结果文件均为0；不是策略的0%成功率。

`cuobjdump`确认原 `kinematics_fused_cu` 仅含sm80 cubin，无PTX。私有重编译使用原cuRobo v0.7.8 commit `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`、原setup.py和数值编译选项，`TORCH_CUDA_ARCH_LIST='8.0;9.0+PTX'`，覆盖全部5个扩展而非只修第一个报错模块。

工具：`scripts/setup/build_robotwin_h_dev_curobo_20260917.py`。新包：`artifacts/runtime/robotwin-h-dev/curobo-sm80-sm90-r1/`。仅CPU/nvcc编译，不运行GPU内核、不pip安装、不写原cuRobo源码/二进制。包内content通过 `/data/` 指向原只读内容。build_manifest记录源版本、编译环境与每个二进制的实际架构。

新评测packet的cuRobo链接及每个子进程PYTHONPATH均明确指向新包，避免共享editable安装再次抢先导入sm80-only扩展。训练、推理参数、专家清单与任务分母不变。旧失败目录不修改。

新增平台作业启动预检 `scripts/setup/check_robotwin_h_dev_curobo_20260917.py`：在独立进程中检查实际导入路径、所有卡的设备架构和cuRobo CUDA调用、双臂FK与规划器warmup；成功后才进入模型评测队列。预检不创建RoboTwin场景、不加载策略、无env.step，不进入任何成功率统计，其RNG不传入后续评测进程。

动态队列现在把失败子日志最后30行同步到平台主日志，不再只暴露笼统的Technical error。自动重试仍关闭。三条平台命令不变。

CPU回归另加 `tests/test_robotwin_h_dev_curobo_20260917.py`：二进制sm80/sm90/PTX、源码一致性、CPU下真实模块导入来源及ABI、sm80-only清单拒绝、子进程导入路径和错误透传、启动预检顺序。CPU核验不冒充H节点GPU实测，GPU预检在用户正式分配的节点上执行。

实际完成验收（14:37 UTC左右）：

- 5/5扩展均实际包含sm80、sm90 cubin及sm90 PTX，整个私有包约18 MiB（content为原内容的只读链接）。
- 完整CPU回归70 passed；UID/GID65534实际导入全部5个新扩展成功，且未创建CUDA context。
- 新源码逐文件与原cuRobo相同，旧源码git状态仍干净，旧扩展依然仅含sm80，确认没有原地覆盖。
- E0、E1、I1真实最终权重均已到位，非root CPU组包为ready:true，新cuRobo runtime路径已进入manifest。对应目录：`e0-preflight-yMKZpOuT`、`e1-preflight-qI8zqreW`、`i1-preflight-aQswiHQQ`。
- 本轮未启动GPU作业、模型推理、RoboTwin场景或rollout；H节点实际CUDA/规划器预检将在重提交后、模型加载前执行。

## 2026-09-17：启动预检的四元数顺序误判修复

22:49平台日志（14:49 UTC）的 `identity rotation test failed on GPU0` 来自新增预检本身。
该预检调用的是 `curobo.curobolib.kinematics.rotation_matrix_to_quaternion`，
不是官方测试调用的 `curobo.geom.transform.matrix_to_quaternion`。
前者进入 `kinematics_fused_kernel.cu::rot_to_quat`，直接存储float4，实际为XYZW，
单位旋转为 `[0,0,0,1]`；其旧WXYZ源码注释与实现不符。
后者和Pose/FK使用WXYZ。原预检错误地把底层CUDA接口按WXYZ断言。

修复只涉及 `check_robotwin_h_dev_curobo_20260917.py` 的底层单位旋转断言与诊断输出：

- 改用XYZW的单位旋转期望值，接受等价整体符号；保持原atol=1e-6、rtol=1e-5，不放宽精度。
- 仍拒绝错误旋转、非单位结果及NaN/Inf。双臂FK和规划器warmup检查保留。
- 每卡打印实际四元数及顺序；每阶段失败打印原因，并保存 `curobo_preflight.json`，`ready:false` 和已完成阶段。失败仍阻止模型评测，不自动重试。
- 不改cuRobo源码或二进制，不交换真实FK/Pose输出，不改模型、动作、seed、场景清单或推理协议。E0/E1/I1共用修复，提交命令不变。

验证：完整CPU回归 **82 passed**；UID/GID65534的数值与诊断测试 **13 passed**；四个Bash入口语法检查通过，三条提交脚本仍755，Python644。
新增回归直接提取原cuRobo两个C++函数体，在CPU数学替身上编译执行，确认单位旋转输出 `[0,0,0,1]`；这验证源码布局，不冒充GPU执行。
原cuRobo跟踪源码git状态仍干净。此次失败的 `i1-eval-A4QWDg0C` 和 `e1-eval-jlfGoCtt` 尚无queue目录，保留不改。

本轮没有启动GPU作业、策略推理或rollout。当前错误已通过源码和CPU数值回归定位并修复，**H节点完整CUDA/FK/规划器预检尚未由本轮实测认证**，仍由实际分配节点在正式队列前执行。
