# ImageWAM / RoboTwin2.0：官方规模 clean 5,000 + random 5,000

2026-09-10，r2。用户澄清此前把数据条数与评测次数混淆，现改为官方 benchmark 的 rollout 数量和流程。仅准备代码、CPU 测试和权限预检；未运行模拟器、专家 seed 生成、训练或 GPU 作业，未修改占卡队列。

## 官方参照与固定规模

依据 [RoboTwin2.0 论文 §4.5](https://arxiv.org/html/2506.18088v1#S4.SS5) 和项目 vendor commit 的 [官方 eval_policy.py](https://github.com/RoboTwin-Platform/RoboTwin/blob/bf44be51cf5717a5595ce59447f2cf5263d2aa95/script/eval_policy.py)：每任务在两种环境下各100次，不是训练 demonstration 条数。

| Phase | 场景配置 | 任务数 | 每任务 rollout | 总 rollout |
|---|---|---:|---:|---:|
| clean | demo_clean | 50 | 100 | 5,000 |
| random | demo_randomized | 50 | 100 | 5,000 |
| 合计 | 分别报告成功率 | 50 | 200 | 10,000 |

所有任务均保留。每阶段各任务分母相同，pooled success rate 与 task macro average 相同。不把两个阶段合并成一个主成功率。

## 本次对齐的三处设置

1. `PHASES = {'clean': 100, 'random': 100}`；覆盖两次 manager/worker 的 `eval_num_episodes`，不读取数据收集配置中的 `episode_num: 50` 来决定评测次数。
2. `EVALUATION.skip_get_obs_within_replan=false`：每次调用 policy eval 前读取观测，保持官方评测循环；policy 自身仍按训练对应的16步 action chunk执行，不改变预测动作或物理步数。
3. 恢复官方正式 rollout 初始化异常处理：专家筛选阶段失败仍跳候选 seed；专家通过后的第二次 `setup_demo` 若失败，直接抛错停止 worker，不替换已接受的 seed。策略异常同样传播；超过 task step limit 未成功计失败。汇总器拒绝不完整结果，不填补缺失样本。

第3项仅由打包脚本应用到本次 `source.tar` 的独立 evaluator，移除该处本地 try/except/reseed 块。**共享 `third_party/RoboTwin/script/eval_policy.py` 未修改**，避免影响其他工作。旧 r1 包和已有输出未覆盖。

## 保持的环境与模型配置

- 全部50任务来自 `_eval_step_limit.yml`；任务步数上限、相机配置、两套环境随机化参数与所引用的官方 commit 已逐文件核对。clean 多出的 `target_actor_segmentation=false` 不启用 mask。
- Aloha-AgileX、头部和双腕 D435；random 使用官方配置的杂物、背景、灯光和台高随机化。
- evaluation seed固定42，候选 scene seed 从 `100000*(1+42)=4,300,000` 开始；使用专家可解场景筛选、unseen instructions。
- 每条记录实际接受的 scene seed、instruction、成功标签、动作步数及任务步数上限。未预冻结跨方法场景；同一个 evaluation seed 不代表已证明未来不同方法逐条配对。
- ImageWAM：14D action/proprio、Qwen128、compact_288x256、horizon16、replan16、denoise10、text CFG1、bf16；每个 checkpoint 使用自己的 processor 和 z-score stats。
- action-only deployment，无 mask/teacher/未来 GT 输入；不改变模型、checkpoint选择或训练协议。
- 8 GPU，每 GPU 最多一个任务；先完整 clean，再完整 random，分别保存结果。
- 保留本地并行调度、三相机视频和逐条日志。本方案对齐的是官方 benchmark 规模、场景配置和评测循环，并非声称工程代码逐字节等同上游，或严格复现官方表中某个模型的分数。

## 提交命令

本地 clean-only 30k ImageWAM：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_imagewam_full50_clean5000_random5000_8gpu_20260910.sh clean30k eval
```

绑定 run：`robotwin-v3-clean-imagewam-30k-8gpu-seed42-20260908-r1`，固定 `checkpoints/weights/step_030000.pt`。检查时最终30k文件仍未出现；缺失时提前退出，不替换成25k、不自动等待或提交。

若明确选择官方已下载 ImageWAM RoboTwin 权重，则用 `official eval`，固定 release `model.pt` step69,900及其相邻 stats。该模型不是本地 clean-only 模型，结果独立标记。

只做 CPU 检查，将 `eval` 改成 `preflight`。不传参数默认 `clean30k preflight`，不会启动模拟器。

旧的 `clean2500_random25000` bash 已更名，请勿再提交旧路径。

## 包、权限及输出

- 新包：`artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official/`，包含独立代码快照、官方流程调整和可读 Vulkan runtime。
- 新 bash 权限0755；包内代码及复制的 runtime 可供非 root 读取。原共享 runtime 父目录权限未变。
- 输出父目录沿用本项目专用的 `runs/robotwin-imagewam-full50-eval-20260910/`（1777），每次生成独立 `PROFILE-MODE-XXXXXXXX/evaluation/`。缓存也使用新建私有目录。
- 输出含 manifest、clean/random resolved config、来源config/stats、独立代码、各阶段逐任务结果和最终 `summary_clean_random/{summary.json,per_task.csv,rollouts.csv}`。最后一项应为10,000条。
- 非 root preflight 仅验证读取、写入和 CPU 配置/权重结构，不能代替 GPU 渲染验收。实际启动仍要求8卡及匹配的550.90.07驱动；不自动安装依赖或改驱动。
- 每次 `eval` 都创建新完整评测，不是自动续评；若中断需先检查日志，不应直接重复提交已完成 rollout。

## CPU 验证

```bash
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest \
  -q -p no:cacheprovider tests/test_robotwin_imagewam_full50_eval_20260910.py
```

结果：14 passed。覆盖两个 checkpoint/processor 契约、100/100次数、10,000条合成日志汇总、缺失/重复/异常标签拒绝，以及用 toy environment 执行实际独立 evaluator 函数：专家阶段拒绝后推进 seed、正式初始化异常直接停止、每步读取观测、成功/超时判定。

- UID65534 `official preflight`：exit0，输出 `official-preflight-YcqZzUh4/evaluation/`；两阶段真实 resolved config 均为100次、逐步读取观测，实际独立 evaluator 与本次预期补丁一致。
- UID65534 `clean30k preflight`：exit2，输出 `clean30k-preflight-rJdOjXeA/evaluation/`；配置、统计和权限检查通过，唯一报告的阻塞为最终30k checkpoint缺失。
- 新 bash 的 `bash -n` 通过。

本轮未进行 CUDA/SAPIEN/cuRobo/4B模型 GPU 实测，因此不宣称完整运行环境已经过 rollout 验收。
