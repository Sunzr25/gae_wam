# GT3D r2：seed42 Standard LIBERO + LIBERO-Plus

## 固定 checkpoint 与训练完成证据

- Run：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r2`
- Checkpoint：上述 run 下的 `checkpoints/weights/step_034720.pt`，9,036,130,248 bytes。
- `trainer_state.json`：global step / scheduler horizon 均为 34,720；training seed 42；8 卡、每卡 batch 10；277,713 frames。
- 训练日志于 2026-09-12 13:11 UTC（北京时间 21:11）写入 `GT control complete`；训练主命令退出码为 0。
- 旧训练队列记录的 `failed` 原因是 `task_exited_with_orphaned_process_group`，不是训练未完成；本轮不重启训练。
- 消费的 checkpoint 指纹：`sha256-sampled-v1:69783ebe731540e0861cf97d3ff48035ec9d2d319feb37acc4c082e7021af4d4`。
- 此 GT 标签是经过抽样映射验证的 simulator-reproduced object world displacement，不能描述成已恢复预处理时保存的原始物体真值。

## 评测协议

仅 evaluation seed **42**，顺序执行：

| Benchmark | 任务/配置数 | 每任务 trials | 总 rollouts |
|---|---:|---:|---:|
| Standard LIBERO | 40 | 25 | 1,000 |
| LIBERO-Plus | 10,030 | 1 | 10,030 |

沿用已有已审计评测 snapshot：`artifacts/launch_bundles/grounding_only_eval_seeds42_43_44_20260907_r1/source.tar`，每个 benchmark 解包到独立 code 目录。

Qwen context 512；action horizon 16；replan 12；10 denoising steps；action-only baseline inference；mask disabled。GT、geometric teacher 和 effect head 不作为部署推理输入。使用本 run 的 dataset stats，并已核对其归一化 min/max 与母实验一致。

未加入其他 seed、方法或训练作业，不改变历史评测输出。Standard 完成且完整性审计通过后，自动开始 Plus。

## 本次实际提交

- 八卡 worker：`GM302-6`，既有 persistent queue。
- 实际任务 ID：`20260912T152641034540Z__libero-gt3d-seed42-standard-plus-20260912-pathfix__6fbc`。
- 启动时间：2026-09-12 15:26:41 UTC（北京时间 23:26:41）。
- 起始工作目录使用 `/tmp`；launcher 自行切换到 `/data/.../maskimagewam`。
- 首次提交 ID `20260912T152607785304Z__libero-gt3d-seed42-standard-plus-20260912__1a17` 在创建子进程前因提交节点 `/data` 路径不在计算节点存在而失败，未产生 rollout；没有覆盖或清除该记录。

已执行的提交命令（**不要重复提交**）：

```bash
bash scripts/cluster/gpu_queue.sh enqueue \
  --name libero-gt3d-seed42-standard-plus-20260912-pathfix \
  --cwd /tmp \
  -- bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_libero_gt3d_seed42_both_8gpu_20260912.sh run
```

输出根目录：`/data/user/mask3dimagewam/maskimagewam/evaluate_results/libero_gt3d_eval_seed42_20260912_r1`。

每个 benchmark 保存 `launch_manifest.json`、`launcher.log`、独立原始结果和完成后的 `completion_audit.json`；两者均完成后写入 `summary_seed42_both.json`。本文件是启动记录，不代表评测完成。

若之后中断，只能在确认本任务已停止后显式使用 launcher 的 `resume`，既有完整结果先审计后跳过，未完成任务由原有 registry 恢复；默认 `run` 拒绝复用已存在 case。

## 已通过检查

- Bash 语法检查、最终 checkpoint metadata/完成标记/config/stats 检查。
- CPU preflight 通过；本轮新增测试与现有结果 registry 测试合计 **16 passed**。
- 校验固定 seed42、两个 benchmark、11,030 总 rollouts、私有输出路径、冻结 manager/worker checkpoint tag 行为及拒绝覆盖。
- 启动后 manager 已确认 8 个 GPU slot、8 个初始 Standard worker；15:28 UTC 首批 worker 已加载 step34720（MoT missing/unexpected keys 均为 0）并进入 Episode 1 实际 rollout；没有启动其他任务。

预计 Standard 约 1–1.5 小时、Plus 约 22–23 小时，合计约一天；这是依据此前同协议测评耗时的估计，不是本次完成承诺。
