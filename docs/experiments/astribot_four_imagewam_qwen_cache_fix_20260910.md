# 四任务 ImageWAM：Qwen 缓存启动修复

2026-09-10。只改代码、生成独立冻结包、执行 CPU 测试/预检；没有生成新 Qwen GPU 缓存、启动训练、改队列、修改失败 run 或删除任何历史产物。

## 原因与修复范围

失败 run：`runs/astribot-four-single-30k-20260910-r1/basketball-imagewam-s30000-seed42-r1`。
日志 `train-20260910T102259Z.log` 显示识别 4 条文本，却仅写入 1 条缓存；实际唯一缓存对应 `back home`。
训练/验证清单的篮球指令是 `put the toy basketball in toy basket frame`，其缓存缺失。
11:36:52 UTC 任务退出，首个 batch 尚未成功读入，weights/state 均为空，其余三个任务尚未启动。

预计算脚本使用 `prompts[local_rank::world_size]`；原启动脚本用普通 Python 单进程调用，却没有隔离平台 rank 变量。
CPU 在 `rank=0, world_size=8` 下复现了“4 条只处理第 1 条”；历史日志未保存父进程环境，不能反查当时 WORLD_SIZE 的具体值。

只改 `scripts/flux2/run_astribot_four_single_30k_8gpu_20260910.sh` 的启动逻辑：

1. Qwen 子进程显式 `LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1`；不全局 export，不改变后续八卡 Accelerate 的环境。
2. Qwen 预计算后、八卡模型初始化前，以 CPU 读取真实 `train.json`、`validation.json`，按实际训练的 DEFAULT_PROMPT 和缓存 reader 校验全部唯一指令。
3. 缺失缓存、上下文长度不匹配、非有限张量或全空 attention mask 直接失败，不进入训练，不用其它指令的缓存顶替。
4. 使用独立 `astribot_four_single_30k_20260910_r2_qwen_fix/source.tar`。与原 r1 包相比只有启动脚本不同；模型、数据、selection、teacher、训练配置及其余源码逐字节相同。

权限审计脚本同步指向新包。旧 run/code、r1 包、日志、已有缓存均未修改。
30k steps、global batch64、分组 LR、seed42、基础初始化、Qwen512、5000-step 保存/验证和四任务顺序完全不变。

## CPU 验证

41 项测试通过，包含新增的 9 项启动/缓存回归：

- 父进程注入 `LOCAL_RANK=7 RANK=7 WORLD_SIZE=8 LOCAL_WORLD_SIZE=8`，真实 shell 命令调用的预计算子进程仍为 rank0/world1，选择全部 4 条提示；父进程环境保持原值。
- 真实缓存 reader 读取 train/validation 各自指令；验证集独有指令也必须有缓存。
- 只有 `back home` 缓存时，拒绝篮球训练；错误长度、NaN/Inf 均拒绝。
- 缓存检查失败时 shell 不会走到模拟训练启动标记。
- r1/r2 包全量逐文件比较，只有启动脚本发生变化。
- 原四任务配置、初始化、teacher 梯度、样本字段及顺序失败即停等回归仍通过。

此外，使用真实失败 run 的 train/validation 清单与旧缓存执行新检查，CPU 正确拒绝缺失的篮球指令，没有修改旧文件。
UID65534（nobody）带 `WORLD_SIZE=8`、`ASTRIBOT_RUN_TAG=r2` 执行整个四任务 `preflight`：四项全部通过、exit0，未创建新训练 run。
两份 bash 语法检查通过；入口0755，新冻结包0644。此权限结果仅适用于当前可访问的挂载环境，不替代平台 GPU 实测。

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_astribot_qwen_launcher.py tests/test_astribot_sequential_launcher.py \
  tests/test_astribot_four_30k.py tests/test_astribot_four_task_imagewam.py tests/test_astribot_basketball.py
```

## 用户重新提交

失败 run 没有可恢复的完整 state；使用新 tag 从相同基础初始化重新开始，保留 r1 失败记录，不做隐式 resume。

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh
```

需要单机 8 卡，顺序 basketball → fold_towel → penholder → pack_gift。末尾加 `preflight` 只做 CPU 就绪检查。
新目录为原 run parent 下各任务的 `*-imagewam-s30000-seed42-r2`；不覆盖 r1，也不复用旧失败 run 的未完整缓存。
原节点本地 RGB 临时缓存并未清理或迁移；新提交沿用原准备流程建立自己的本地缓存。

CPU 通过不等于完成 GPU 训练 smoke；本轮没有实际启动 4B 模型或训练 step。
