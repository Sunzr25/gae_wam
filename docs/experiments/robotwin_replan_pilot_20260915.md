# RoboTwin：不重训的 replan 16 / 8 小规模测试

本轮只准备代码及执行 CPU 测试，没有新训练、模型推理、expert 轨迹或 simulator rollout。

## 提交

默认 CPU 检查（不访问 GPU、不运行仿真）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_replan_pilot_8gpu_20260915.sh preflight
```

平台分配八卡后，提交以下**一整行**启动测试：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_replan_pilot_8gpu_20260915.sh eval
```

脚本优先读取平台 `CUDA_VISIBLE_DEVICES`。如平台不设置该变量，默认使用已分配节点的 `0,1,2,3,4,5,6,7`；不能在共享未分配节点直接执行 `eval`。也可以用 `ROBOTWIN_REPLAN_GPU_IDS` 显式指定分配的 1–8 个 GPU 标识。

`pilot` 模式只执行首个 Random 任务的四个配置，共 40 条 policy rollout，然后停止。这是独立的一次运行；当前不提供自动续跑，勿将再提交 `eval` 误认为续跑。

默认输出父目录：

```text
/data/user/mask3dimagewam/runs/robotwin-replan-pilot-20260915/
```

每次生成独立的 `eval-XXXXXXXX/evaluation`，开头日志会打印准确路径；不会写入历史全 50 任务目录。新父目录具有跨账号创建子目录权限，作业内部文件归提交账号所有。提交脚本为 755。

## 固定比较

| 方法 | 预测 horizon | 执行后重规划 | 去噪步数 |
|---|---:|---:|---:|
| ImageWAM | 16 | 16 | 10 |
| EffectWAM | 16 | 16 | 10 |
| ImageWAM | 16 | 8 | 10 |
| EffectWAM | 16 | 8 | 10 |

两个方法均使用已经评测的 training seed42、最终 step030000。公共网络/processor、BF16、Qwen128、相机拼接、归一化、qpos 控制、gripper 路由、指令类型、任务成功判据和 timeout 保持现有配置。action-only 部署，不启用 teacher/mask、未来图像生成或新的 action ensemble。

每个方法的 r16/r8 有效配置只允许 `EVALUATION.replan_steps` 和输出命名不同。相对历史全量评测，另有明确列出的开发集变化：任务子集、每任务条数、共同冻结初态与指令、独立目录及无额外动作的记录 hook；这些共同应用于四个配置。配置 diff 在准备阶段实际验证，不是依赖配置文件名猜测。

## 任务与预算

| 任务 | 操作类型 | Random | Clean |
|---|---|---:|---:|
| click_alarmclock | 固定目标接触 | 10 | 5 |
| pick_diverse_bottles | 抓取 | 10 | 5 |
| place_cans_plasticbox | 多物体入盒 | 10 | 5 |
| open_microwave | 关节物体开合 | 10 | 5 |
| handover_block | 双臂交接 | 10 | 5 |

单个配置 Random50、Clean25；四个配置合计 **300 条 policy rollout**。

这是看过历史成绩后的探索性开发任务组，按操作类型选取，不是预注册测试集。不能用这五个任务推断全 50 任务提升。

共同场景采用已有 `build_robotwin_expert_seed_manifest.py`：

- Random 候选 scene seed 从 `8710000` 开始；Clean 从 `8610000` 开始。
- 每个 phase/task 的 expert 最多尝试 100 个候选，10 组共最多 1000 次 candidate setup/expert attempt；通常取得所需数量后提前结束。这个成本独立于 300 条 policy rollout。
- 第一次 expert 成功后固定该 scene seed 及 unseen 指令，不读取 policy 胜负。
- `instruction_selection_seed=20260915`；policy 配置中的 inference seed 仍为 42。底层环境原有 scene-seed 设置顺序不改。
- 四个配置共用同一 manifest，不重复做 expert 筛选；固定场景 setup 失败直接报技术异常，不跳 seed。

## 执行顺序与配对

`eval` 首先只运行 `click_alarmclock/random` 四个配置，合计 40 条 policy rollout，并生成 `pilot_report/`。检查成功后才启动其余 9 个 phase/task 单元，每个 GPU 同时最多一个进程；同单元四个配置顺序执行、使用同一个 GPU。是否继续取决于协议/配对检查，不取决于哪个方法获胜。

复用冻结正式 evaluator，仅在私有副本增加记录 hook：

- policy setup 之前记录 episode 启动，防止重复和超预算；
- 从首次已有 `observation` 缓冲记录三相机 RGB 和 proprio 身份；
- 后续配置在第一次 policy 动作前检查与本单元首个配置一致，不一致就停止；
- 记录真实模型调用次数、推理耗时、policy 步数和 episode wall time；
- 原有成功标记及视频逻辑不改，不新增 `env.step`、`get_obs` 或 render。

指令、scene seed、初始 RGB/proprio 的一致性不能冒充全量隐藏物理状态认证。GPU/SAPIEN 的逐像素可复现性尚待首组实际试跑；失败时不能换 seed 或放宽检查后静默继续。

`budget_ledger.json` 在启动子进程前预留该 job 的完整 policy episode 预算。技术异常记录为 technical_error，不填成失败，不自动重试。独立的 `policy_episode_starts.jsonl` 记录实际开始次数（包括 setup 中断）。二次运行同一 packet 会拒绝，防止重复评测；尚未完成记录保留等待人工处理。不停止其他平台任务。

## 结果读取

主要输出：

- `manifest.json`：checkpoint、任务、协议和来源。
- `resolved_configs/config_diff.json`：历史配置→开发配置及 r16→r8 的实际 diff。
- `seeds/<phase>/<task>/`：expert 候选记录、固定场景及指令。
- `logs/`、`budget_ledger.json`：进度及异常。
- `code/evaluate_results/robotwin/<checkpoint-tag>/<phase>-<method>-r<replan>/<task>/`：正式 outcome、初始观测身份、实际启动记录与视频。
- `pilot_report/`：首组成本和配对检查后的结果。
- `summary/summary.json`、`per_task.csv`、`replan_contrasts.csv`、`rollouts.json`：四配置汇总、各方法 r8−r16，以及 EffectWAM 增益减 ImageWAM 增益。

运行过程中也可 CPU 只读查看（替换准确 packet 路径）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /data/user/mask3dimagewam/.target3d_venv/bin/python /data/user/mask3dimagewam/maskimagewam/scripts/analysis/robotwin_replan_pilot_20260915.py summarize --packet /完整路径/evaluation
```

仅完整的四配置匹配单元进入比较汇总，未完成单元保留在日志/ledger，不补零。保留全部负向结果，不以新结果调整 checkpoint、任务、seed 或 timeout。

## 验证与限制

CPU 测试覆盖：16/8 队列消费但首 8 个预测动作不变、输入不变、qpos 路由不变、私有 evaluator 除观察 hook 外 AST 一致、RNG 不变、初态 mismatch 拒绝、重复启动/预算拒绝、正式 outcome 计数/技术异常、四配置聚合及部分结果不补零。

```bash
cd /data/user/mask3dimagewam/maskimagewam
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider tests/test_robotwin_replan_pilot_20260915.py
```

历史 ImageWAM job 的中间目录存在跨账号读取限制。本次复制了少量实际配置和源码到独立 `artifacts/launch_bundles/robotwin_replan_pilot_20260915_r1/reference/`，没有修改历史目录权限。checkpoint 本体直接只读复用，不复制大权重。

目前没有真实 GPU smoke，不能承诺跨机器 GPU runtime、expert planner、起始 RGB 匹配或性能提升已经通过。尚无本次实测时长；首组完成后再估计余下时间。

实际验证：新测试与已有 seed-manifest/setup-replay 测试合计 **24 passed**；`bash -n` 通过；已以 UID/GID 65534、无附加组实际运行整条 CPU preflight，成功生成 `/data/user/mask3dimagewam/runs/robotwin-replan-pilot-20260915/preflight-VT5YDr6K/evaluation`。验证记录见 `artifacts/reports/robotwin_replan_pilot_preparation_20260915/validation_report.json`。
