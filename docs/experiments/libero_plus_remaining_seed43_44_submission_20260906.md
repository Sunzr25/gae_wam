# LIBERO-Plus：补齐 seed 43/44 消融评测

2026-09-06。当前仅准备、预检，**未提交作业，未启动策略训练或正式评测**；不改变正在运行的星尘 mask 队列。

## 提交命令

使用与此前评测相同的镜像、`/intern` 共享盘挂载，申请 **单节点 8×A800 80GB**。将下面这一条填入平台任务启动命令，不要在交互单卡直接长跑：

```bash
env PREFLIGHT_ONLY=false NUM_GPUS=8 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_libero_plus_remaining_seed43_44_8gpu.sh
```

这里是提交到平台的 **评测任务**，不是重新训练。43/44 是 evaluation seed；全部复用训练 seed 42 的 paper-matched 最终 `step_034720.pt`。不使用 FullAlign 的 2500-step screening 权重。

| 顺序 | 模型 | 测评 seed | 新增 rollout |
|---|---|---:|---:|
| 1 | DirectAlign | 44 | 10,030 |
| 2 | GeoEffect 2D-only（r2） | 44 | 10,030 |
| 3 | FullStateAlign | 43 | 10,030 |
| 4 | FullStateAlign | 44 | 10,030 |
| 合计 | 四项串行，每项内部 8 卡并行 | | 40,120 |

范围限定为刚才讨论的 **LIBERO-Plus 全量 10,030 任务、每任务 1 次、trial 0**。不额外启动标准 LIBERO Full40，不重跑 seed 43/44 已完成的 ImageWAM、GeoEffect，也不重新跑 seed 43 的 DirectAlign/2D-only。

每一项先运行 method-only，再读取对应 seed 的已有 ImageWAM 结果生成严格配对报告。新结果沿用 `evaluate_results/libero_plus_fourway_eval_seed{43,44}_full10030`，DirectAlign/2D-only 的原有评测 ID 不变；FullAlign 新增 `-full-state-align` 后缀。报告中使用实际方法名，不再把所有消融都显示为 GeoEffect。

完成项有结果指针和 summary 后会被复用；未完成项沿用现有 manager 的逐任务恢复逻辑。任一阶段报错，后继项不继续。重提应使用同一运行账号，且不要同时重复提交这一任务。

## 权限处理与验证

发现并处理了以下实际问题，未对整个仓库执行递归 `chmod 777`：

- FullAlign 最终权重的 `checkpoints/weights` 原为 `700`，权重、stats、完成回执原为 `600`。已为评测所需目录增加遍历/读取权限、所需文件增加读取权限；未开放训练状态写权限。
- seed 43 的部分 ImageWAM 历史逐任务结果原本不能被非 root 读取。已对 seed 43/44 基线结果中用于比较的 JSON/YAML 和路径目录补齐读取/遍历权限，内容保持不变。
- 为这四项预建结果根、结果指针目录和报告目录，并给予写权限；本次 launcher 日志目录及既有两个 Hydra 日志文件也已处理。已有基线评测目录没有增加写权限。
- LIBERO-Plus 环境补丁、manifest 在内容完全一致时不再重复写只读输入；Git 只对明确的 LIBERO-Plus checkout 使用单次 `safe.directory` 配置，不修改全局 Git 配置。
- Numba 缓存移到 `/tmp/libero-plus-remaining-uid<UID>/numba`，Matplotlib/XDG 缓存也放到同一任务用户目录，不依赖共享虚拟环境或他人的缓存目录可写。
- 当前交互容器已有 root-owned `/tmp/robosuite.log`，已补齐该单个日志的写权限；新 GPU 作业仍需使用之前成功运行 LIBERO-Plus 的镜像与系统依赖。

验证结果：

- 以 `nobody`（UID 65534）运行四项 `PREFLIGHT_ONLY=true`：**PASS**，没有启动 rollout；完整读取 seed 43/44 各 10,030 条基线，检查 seed 与最终 baseline checkpoint。
- 同一非 root 身份加载实际 LIBERO-Plus 环境、官方初态并各运行一步：七个官方扰动轴 **7/7 PASS**（CPU/OSMesa，无策略推理）。
- Bash 语法检查通过；`test_libero_plus_protocol.py`、`test_target3d_eval_manifest.py`、`test_compare_libero_geoeffect_pair.py`：**7 passed**，包含只读 prepared manifest 不重复写的回归测试。

这些是当前挂载与环境的权限/CPU 预检，不冒充新分配节点上的 8 卡策略 smoke。正式入口会检查恰好可见 8 张 GPU。

## 日志、报告与时间预算

Launcher 日志：`artifacts/launcher_logs/libero_plus_remaining_seed43_44/`，每次运行独立时间戳/UID/PID 文件。

每项配对报告写到各模型 run 的 `evaluation/libero_plus_full10030_eval_seed{43,44}/comparison.{json,md}`，含总体、七扰动轴、难度、suite 统计及配对检验。

以刚完成的 seed 44 约 22–28 小时/模型的速度粗估，四项串行约 **90–115 小时**，建议平台时限至少 **120 小时**；实际取决于节点吞吐、成功率对应的 rollout 长度和共享盘负载。此预算不涉及先前星尘真机训练的每模型 36 小时限制。
