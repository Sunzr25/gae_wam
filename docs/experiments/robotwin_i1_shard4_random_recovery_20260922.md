# I1 shard4：只恢复 Random，保留 Clean

## 平台提交

分配独立八卡 GPU 作业；整行复制，不要拆开路径与文件名：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_i1_30k_seed42_shard4_random_recovery_8gpu_20260922.sh
```

追加 `preflight` 只做 CPU 预检，不执行评测。

## 范围与故障证据

- 原作业：`runs/robotwin-i1-full30k-eval-seed42-4x8gpu-20260921-r1/shard4/evaluation`。
- 原 Clean 已完成 12 tasks、1200 episodes，成功 1011（84.25%）；保留且不重跑。
- 原 Random 在 2026-09-22 10:52 UTC 因 `dump_bin_bigbin` 的 post-expert policy setup 报错而退出：`Objects is unstable in seed(4300002), unstable objects: garbage`。
- 已检查原片全部 12 tasks，没有已完成 Random episode 或 task result；不是从部分成功结果择优重跑。
- 新目录：`/data/user/mask3dimagewam/runs/robotwin-i1-shard4-random-recovery-20260922-r1`。
- 本次仅 Random 12 tasks × 100 episodes = 1200；每卡一个 worker。
- 使用 I1 原最终 step030000，training/evaluation seed 均为 42；原 candidate seed 起点 4300000、expert admission、推理与终止规则均不变。
- 复制原作业冻结 evaluator，不使用当前工作树的 trainer/evaluator 改动。只迁移输出、私有代码和统计文件路径。
- 原 Clean、原失败 Random 日志和其他分片均不覆盖；新 `result_sources.json` 仅替换 shard4/random 的聚合来源。

这是用户授权的一次技术故障重提，与已运行的 E3 shard4 恢复方式相同，**不是已证实根治物理初始化不稳定的补丁**。不更换 seed，不关闭稳定性检查，不给异常填失败标签，不自动重试。若同类错误再现会停止并保留日志。

原协议不是固定逐条场景集合，相同评测 seed 不保证不同进程实际接纳的场景/指令逐条相同；最终统计保留该限制。

## 权限与验证

入口模式 0755；新输出根、packet、code 工作目录和 Random 结果目录设为 01777，平台 UID 可创建自己的日志及缓存；共享原始目录只读。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider tests/test_robotwin_i1_shard4_random_recovery_20260922.py
runuser -u nobody -- bash scripts/flux2/run_eval_robotwin_i1_30k_seed42_shard4_random_recovery_8gpu_20260922.sh preflight
```

测试覆盖仅启动 Random、保持 seed/推理配置、冻结源一致、失败不自动重试、原 Clean 复用，以及仅替换新 Random 来源的全量聚合。CPU 预检不加载 policy，也不启动 simulator；GPU/驱动与 cuRobo 实测由正式提交节点的启动预检执行。

2026-09-22 实际检查：12 项 CPU 测试全部通过（1.15s）；`nobody` 用户运行完整 bash preflight 通过；shell 语法及 0755/01777 权限检查通过；1608 个冻结源文件与原 I1 packet 一致。Resolved config 差异只有统计文件/代码/输出路径及 Hydra 输出时间。准备阶段未启动评测、训练或 GPU 作业。

全部分片结束后可另行执行 CPU 聚合，结果写新恢复目录，不改旧主表：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/prepare_robotwin_i1_shard4_random_recovery_20260922.py aggregate
```
