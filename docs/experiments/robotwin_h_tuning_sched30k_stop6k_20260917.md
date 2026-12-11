# RoboTwin H 卡筛选：30k 学习率周期，独立运行到 6k 停止

本协议取代此前的独立 6k cosine 筛选。旧脚本、配置、日志保留，不修改旧 run。

## 实际规则

- `max_steps=30000`，cosine scheduler horizon=30000，warmup=1500。
- 筛选任务 `stop_after_steps=6000`；不是实际运行 30k。只保存 `step_006000.pt`。
- 最终独立 30k 任务使用同一配方，只将 `stop_after_steps` 置为 null，并换输出目录和实验名称。
- `resume=null`，不从旧短训权重/优化器续训；后续 30k 同样从共同基础初始化开始。
- E1/E2/E3/E4 的几何监督 ramp=1500；E0 保留其正式 30k 参考配方 ramp=100。不能把 E0 也改为1500后声称其余配方未变。
- clean-only、50任务/2500条、2475 train/25 val、global batch384、峰值LR、所有 loss 权重、teacher、mask-disabled、Qwen128、seed42、BF16均保持本批各配置原设定。
- `save_every=0`、`save_training_state=false`，只保留实际停止步的最终权重；无中间 ckpt/optimizer state；没有自动评测或自动30k训练。
- 仍使用冻结的20260909训练源码，不修改 trainer/model/evaluator。

E1/I1 在第6000步 action LR约9.4034e-5，video LR约2.8252e-5。两者与其各自正式30k前6000步使用同一学习率曲线；这个节点尚未完成退火，仍只是早期筛选，不能保证最终30k的排名。

## 平台提交

每条为独立八卡作业，整条命令放在同一行。请使用带 `sched30k` 的新文件，旧名字仍保留旧协议。

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e1_sched30k_8gpu_20260917.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_i1_sched30k_8gpu_20260917.sh
```

E0/E2/E3/E4同样提供 `submit_robotwin_h_e0/e2/e3/e4_sched30k_8gpu_20260917.sh`，替换相应ID后各自单独提交。不是一台八卡机同时运行所有配置。

仅CPU预检：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_h_tuning_sched30k_8gpu_20260917.sh e1_balanced preflight
```

未来获准的独立30k（本轮不执行）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_h_tuning_sched30k_8gpu_20260917.sh e1_balanced train30k
```

输出父目录沿用 `/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/`，使用全新子目录：

- 筛选：`<trial>-seed42-sched30000-stop6000-r1/`
- 完整重训：`<trial>-seed42-sched30000-stop30000-r1/`

旧 `<trial>-seed42-6000steps-r1` 不删除、不覆盖。新入口拒绝覆盖已经存在的 run，也不会隐式resume。

## 配套评测和验证

评测准备脚本已改为按实际 `stop_after_steps` 查找最终checkpoint，不会错误等待 `step_030000.pt`。部署仍为原 action-only 路径；评测仍需训练后单独提交。

CPU测试验证：新6k与完整30k有效配置仅有停止步与实验名称差别；冻结scheduler的所有参数组前6000步逐步相等；冻结trainer的早停分支在6000保存并返回；只接受实际最终权重；旧6k协议仍兼容。不是4B模型GPU训练测试，也不声称两个独立多卡训练能逐bit复现。

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_robotwin_h_tuning_20260917.py -p no:cacheprovider
```

训练时间仍按实际6000步计，不会因scheduler horizon为30000增加为五倍。旧短训的实测吞吐可作时间参考，但新运行须重新初始化。

日志可能显示 `step=6000/30000`；分母是scheduler horizon，实际在6000步进入已有早停分支并保存权重。

## 本轮实际验收与操作

- 51项CPU测试通过，14.46秒；没有构建4B模型或调用GPU。
- 7个新bash文件语法通过且均为755。
- UID/GID65534完成E0/E1/E2/E3/E4/I1的sched30k-stop6k CPU预检，以及E1独立完整30k CPU预检，全部通过。
- 新版训练、模型推理、评测均未启动。旧E0在用户追加同意后于2026-09-17 06:52:06 UTC取消，task ID为 `20260917T061649550835Z__robotwin-e0-reference-clean6k-seed42-20260917__40c0`。仅取消子任务，占卡worker仍在线、allocation retained；没有取消用户平台的E1/I1。
- 旧日志、配置、checkpoint均未删除或覆盖。
- 验证索引：`artifacts/reports/robotwin_h_tuning_sched30k_stop6k_20260917_r1/validation_report.json`。
