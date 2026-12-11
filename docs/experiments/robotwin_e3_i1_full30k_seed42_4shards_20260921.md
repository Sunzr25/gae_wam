# E3 / I1：最终 30k、eval seed42、各四个 8 卡评测分片

2026-09-21 准备。本轮不启动模型推理、模拟器或评测，不修改训练作业。

## 协议与权重

- E3：`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/e3_weakagree-seed42-sched30000-stop30000-r1`。
- I1：`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/i1_matched-seed42-sched30000-stop30000-r1`。
- 只使用各自的 `checkpoints/weights/step_030000.pt`；必须同时存在匹配的 `completion.json`，并通过 CPU 权重结构和方法元数据校验。不回退 6k，不改为续训或旧基线。
- Training seed=42；本次 evaluation seed=42。此前 E1 完整评测为 evaluation seed=43，不应当作同 seed 严格配对比较。
- 每个模型：Clean 50 任务 × 100 次，Random 50 任务 × 100 次，总计 10,000 rollouts。
- 使用 E1 已完成全量评测的冻结 evaluator/source bundle、推理协议及相同任务分片：13/13/12/12 个任务；每片分别覆盖其任务的 Clean 和 Random，依次执行。
- 每个分片是一个独立 8 GPU 作业，一卡一个任务；两种方法都同时提交时共 8 个作业 / 64 卡。也可分批提交，不能在同一组 8 卡上同时启动多个分片。
- action-only、bf16、action horizon=16、replan=16、denoise=10、text CFG=1、unseen 指令、compact_288x256、原有每任务时限。无 mask/teacher/effect-head 推理。
- 沿用历史 expert-admission 协议，候选 scene seed 起点为 4,300,000；不是 HPO 的固定 10 场景 panel，也不保证两方法实际接纳的初态逐条配对。
- 保留历史模拟器及其已知 clutter-reset 限制，不混入 HPO 修订版。这个任务只准备匹配评测，不更改 benchmark 行为。

## 平台提交命令

每一行单独提交一个 8 卡作业。保持 `bash` 与完整脚本路径在同一行。
准备时两模型仍未生成最终 30k 完成标记；请训练结束后提交。提前提交会在 GPU 初始化前报缺少最终权重并退出，不会占卡等待。

E3：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_e3_30k_seed42_shard1_8gpu_20260921.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_e3_30k_seed42_shard2_8gpu_20260921.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_e3_30k_seed42_shard3_8gpu_20260921.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_e3_30k_seed42_shard4_8gpu_20260921.sh
```

I1：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_i1_30k_seed42_shard1_8gpu_20260921.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_i1_30k_seed42_shard2_8gpu_20260921.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_i1_30k_seed42_shard3_8gpu_20260921.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_i1_30k_seed42_shard4_8gpu_20260921.sh
```

任意一条命令末尾加 `preflight` 即为仅 CPU 预检。`cpu_ready=true` 不代表最终权重已完成，须同时查看 `submission_ready`。

## 输出与汇总

输出根目录：

```text
/data/user/mask3dimagewam/runs/robotwin-e3-full30k-eval-seed42-4x8gpu-20260921-r1
/data/user/mask3dimagewam/runs/robotwin-i1-full30k-eval-seed42-4x8gpu-20260921-r1
```

每个根目录的 `plan.json` 列出完整任务划分。
每片配置及日志位于 `shardN/evaluation/`；真实结果路径以该目录 `manifest.json` 的 `result_dirs` 为准。
每片完成后有 `summary_clean_shard.json`、`summary_random_shard.json`。
四片全部结束后分别运行以下 CPU 汇总：

```bash
cd /data/user/mask3dimagewam/maskimagewam
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/prepare_robotwin_e3_i1_full30k_seed42_4shards_20260921.py aggregate --method e3
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/prepare_robotwin_e3_i1_full30k_seed42_4shards_20260921.py aggregate --method i1
```

生成各自的 `summary_full50/summary.json` 与 `per_task.csv`。汇总检查真实逐 rollout 记录、100 次分母、重复/缺失、checkpoint/seed/推理配置及任务覆盖；不能把技术失败补成任务失败。

已启动分片有独占 `execution_claim.json`。重复提交会拒绝，不自动重试或覆盖；技术异常时先保留日志再决定后续补跑。

## 权限、运行环境与验证

- 9 个新增 shell 文件均设为 755；Python/测试/文档可读。只调整新输出目录的写权限，未对训练目录或其他实验做 chmod。
- 全部 8 个分片已用非 root `nobody`（UID 65534）完成 CPU 检查，含配置、基础资源读取以及新结果目录真实写入测试。证据为每个输出根的 `nonroot_preflight_20260921.json`。
- 16 份 resolved configs 与 E1 对应分片核对：归一化输出/权重路径及无效的 Hydra 时间戳目录后，只有 seed 43→42 和跟随 seed 的 `target3d_runtime.perturbation_seed` 改变。该额外扰动功能参数仍全为 0。证据为 `protocol_validation_20260921.json`。
- 11 项 CPU 回归测试通过，覆盖 I1 空几何元数据、E3 元数据一致性、未完成/6k 权重拒绝、缺失/重复 rollout、错误 seed/checkpoint/协议、两模型四分片汇总及启动门槛顺序。
- 复用已准备的 cuRobo SM80/SM90 与 Vulkan runtime；当前已有驱动版本 550.90.07 / 565.57.01 对应 runtime。实际分配节点仍需启动时通过 8 GPU、驱动匹配及 cuRobo 检查，不在本轮借用 GPU 验证。
- 本轮没有开始训练、模型推理、模拟器 rollout 或 GPU 作业，也未改变 E1 历史结果。

测试复现：

```bash
cd /data/user/mask3dimagewam/maskimagewam
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data/user/mask3dimagewam/.target3d_venv/bin/python -m unittest tests.test_robotwin_e3_i1_full30k_seed42_20260921 -v
```
