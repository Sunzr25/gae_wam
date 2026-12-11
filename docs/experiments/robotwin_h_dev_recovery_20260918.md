# RoboTwin HPO dev：任务初始化修复与剩余评测

2026-09-18。本轮仅代码修复、CPU验证与准备提交；没有启动GPU、策略推理、expert回放或新场景。

## 根因与修复边界

三组原队列均因 `random/open_laptop` 的 `AttributeError: 'open_laptop' object has no attribute 'arm_tag'` 退出。
固定清单路径不再执行expert，但原任务仅在 `play_once()` 开头初始化这个成功判定字段。
对50任务的self字段读写静态审计又发现 `place_object_scale.arm_tag` 和 `put_object_cabinet.arm_tag/origin_z` 同类问题。

新packet中仅在三个 `setup_demo()` 末尾加入与原expert相同的确定性初始元数据赋值，逐次reset重新计算。
不运行expert、不增加RNG或env.step调用；`check_success()`、模型、动作、图像、checkpoint、seed、指令和步数上限不变。
其余47任务源码不变；共享RoboTwin、冻结source.tar、旧packet、seed43正式评测及历史结果都未修改。
工具：`scripts/analysis/robotwin_fixed_task_init_20260918.py`，由HPO组包器调用。
每份新packet保存 `task_initialization.patch` 与 `parent_child_config_diff.json`；配置只允许新目录映射和继承的训练output_dir时间戳差异。
静态审计和CPU对象fixture并非完整GPU模拟器验收。

## 保留与续跑

以下目录均位于 `/data/user/mask3dimagewam/runs/robotwin-h-dev-eval-20260917/`：

| 配置 | 原目录 | 保留episode | 剩余episode | 新目录 |
|---|---|---:|---:|---|
| E0 | e0-eval-FNvOWN8u | 130 | 870 | e0-remaining-20260918-r1 |
| E1 | e1-eval-BMKzc24c | 120 | 880 | e1-remaining-20260918-r1 |
| I1 | i1-eval-yHqQW0Tl | 130 | 870 | i1-remaining-20260918-r1 |

原队列均已收尾，无running项。失败open_laptop没有已完成episode。
每组最终仍为clean500 + random500 = 1000，不删任务、不补零。

`scripts/analysis/resume_robotwin_h_dev_eval_20260918.py` 验证旧ledger、checkpoint命令、10条唯一episode、准确seed/指令、固定清单receipt和成功计数。
新packet通过链接只读引用完整任务结果，执行队列完全排除这些任务；保留原日志、视频、失败记录。
如果失败任务已有任何完成episode，拒绝整任务重跑，不能根据胜负重试。
同一续跑目录只允许执行一次，重复提交拒绝；无自动重试。
先执行三个修复任务的clean/random，及早检查修复路径，随后保持剩余队列顺序。
新ledger同时记录保留项来源和新执行项，完整后才能生成1000条最终汇总。
工具复用最终汇总的 `validated_task` 校验和原队列调度实现，不另外写模拟器流程。

## 平台命令：每条八卡，不再重提原全量入口

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_e0_remaining_8gpu_20260918.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_e1_remaining_8gpu_20260918.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_i1_remaining_8gpu_20260918.sh
```

追加 `preflight` 为仅CPU检查。GPU启动仍使用已修复的Vulkan/cuRobo环境预检。
进度：各新目录 `queue/ledger.json`；最终结果：`evaluation/summary/`。
新汇总引用旧素材，所以不要删除原目录。

## 已完成验证

- 全套相关CPU回归 **89 passed (29.26 s)**。
- 执行三个任务真实源码中的setup/check_success方法和原expert的动作前赋值，CPU对象fixture覆盖左右两侧和重复reset；元数据一致、成功/失败判定保留、NumPy RNG状态未变。
- CPU模拟子进程跑通“保留＋剩余”的1000条汇总；验证不重复启动保留任务、不改旧结果，以及拒绝活跃队列、重复提交、部分已有episode。
- 三份真实checkpoint/源配置/历史记录的续跑准备均 `ready:true`，数量如上。
- UID/GID65534实际执行三条bash的CPU preflight通过；在新work、packet和clean/random结果根目录创建、读写并清理临时权限测试文件通过。
- 四个新bash均755，Python644；仅新输出根目录1777供平台UID写入，旧目录权限未改。
- 尚未启动修复后的H卡任务闭环；不能将CPU fixture测试写成真实GPU验收。

复现测试：

```bash
cd /data/user/mask3dimagewam/maskimagewam
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_robotwin_h_dev_recovery_20260918.py tests/test_robotwin_h_dev_curobo_20260917.py tests/test_robotwin_h_dev_runtime_20260917.py tests/test_robotwin_h_dev_eval_20260917.py tests/test_robotwin_h_tuning_20260917.py tests/test_robotwin_eval_seed_manifest.py -p no:cacheprovider
```
