# LIBERO training seed44：ImageWAM / 2D+3D 训练 + 三 seed 评测

## 两个独立八卡提交入口

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_libero_imagewam_trainseed44_eval3_8gpu_20260912.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_libero_2d3d_trainseed44_eval3_8gpu_20260912.sh
```

默认执行完整流程，不提交队列。末尾加 `preflight` 仅做 CPU 检查；若训练已完成、评测中断，确认旧进程退出后沿用原提交账号，末尾加 `eval-resume` 接续，不重新训练。

## 与 seed43 的关系

直接继承 `artifacts/launch_bundles/libero_trainseed43_eval3_20260912_r2` 的归档，不重新抓取当前工作区源码。新包是 `artifacts/launch_bundles/libero_trainseed44_eval3_20260912_r1`。

- 两个方法各自训练配置仅改 training seed43→44、output_dir、wandb.name。
- 97 个模型、teacher、dataset、trainer、训练入口和 Accelerate/DeepSpeed 执行文件与 seed43 逐字节一致；evaluation_source.tar 完全一致。
- 控制程序只调整 training-seed 标识、目录、配置名和独立端口29585/29587；evaluation seeds **42/43/44 均不变**。
- 保持共同基础初始化、10epochs/34720steps、batch10×8/accum1、LR1e-4、bf16、Qwen512、1712 demonstrations/277713 frames。
- 2D+3D 仍为原 reconstructed V1 teacher、loss_weight=.02、edit/action=1/1、agreement=.5、ranking=0；不是 GT3D、Grounding-only 或 FullAlign。
- 保持原 save_every=1000；权重长期保留每5000步、最终和最新，恢复状态保留最新。只清理各新 run 自己的中间文件。
- 历史母 run 的完整 dirty 源码缺失限制同 seed43 文档，未将当前冻结实现声称为历史源码的逐字节复原。

母/子配置 diff、seed43→44 diff 和每个 case 的 resolved config 均在新包 `plans.json`，控制程序差异在 `controller_diff_from_seed43.patch`。入口消费归档和 plans 的校验值。

## 顺序、计数和输出

每方法：独立从基础初始化训练34720步 → Standard LIBERO seeds42/43/44，各1000 → LIBERO-Plus seeds42/43/44，各10030。只用各自新 run 的最终 `step_034720.pt`；每方法33090 rollouts。

输出父目录：`/data/user/gae_wam/ImageWAM/runs/libero-trainseed44-20260912/`

- ImageWAM run：`libero-imagewam-e10-trainseed44-r1/`。
- GeoEffect run：`libero-geoeffect-e10-lw0p02-trainseed44-r1/`。

各 run 中：`logs/train.log`、`checkpoints/`、`training_complete.json`、`evaluation/seed{42,43,44}/{standard,plus}/launcher.log`、各 case 的 `completion_audit.json`，最后汇总为 `evaluation/all_seeds_summary.json` 和 `.csv`。

训练异常不进入评测，不自动重跑/覆盖已有训练；训练中断需另行核对恢复状态。评测断点接续通过同 checkpoint/配置门禁和已有 canonical result registry 完成。

## 检查和资源

seed44 新测试与 seed43 pipeline 回归共 **35 passed（20.58s）**：覆盖 source 继承、配置与推理协议、实际构造函数的 seed44 小型 CPU 公共参数一致性、最终 checkpoint 的 training-seed 门禁、失败不进入评测、已完成 case 续评复用、冻结 manager/worker 的真实输出路径。没有加载完整4B模型或执行模拟器。

两个入口均755；非root UID65534 两条 CPU preflight通过；新父目录1777，run由实际提交账号创建。未修改旧seed43脚本、冻结包、结果和任何运行任务。

每条新训练要求至少220GiB空闲；seed43/44四条若全并行应分别预算，不能把同一块剩余空间重复算四遍。准备脚本不代表磁盘已为未来作业预留。

本轮仅准备：没有训练、GPU作业、模拟器rollout被启动，也没有停止或改动其他任务。
