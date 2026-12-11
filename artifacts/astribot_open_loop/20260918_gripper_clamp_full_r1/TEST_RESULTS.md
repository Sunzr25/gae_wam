# 夹爪限幅测试记录

2026-09-18，CPU 执行，未加载模型权重，未连接机器人。

- 部署与开环指标回归：59 passed in 8.71s。
- 四任务 × 两方法各一条轨迹 smoke：通过。
- 全量：200 条共同验证轨迹、121,918 个已保存预测动作段；两方法使用相同限幅。
- 360 行历史原始指标重新计算吻合，原始 NPZ/日志/指标未覆盖。
- 所有动作段检查有限值、旋转和夹爪范围；限幅后静态指令检查拒绝数为 0。
- 每条轨迹选首段、末段、最大限幅段，调用真实 Python 接口 validate_response；原始与限幅合计 2,396 次检查，与全量向量化检查一致。
- 非夹爪动作维度、输入状态、GT、配对帧和随机种子不变。
- NaN/Inf 仍拒绝；机器人侧严格范围、旋转和时效检查未放宽。
- 此检查不是闭环成功率或安全认证。完整模型推理、网络时延、实时轨迹生成和真机执行未在本次全量重算中运行。

运行目录：`/data/user/mask3dimagewam/maskimagewam`

实际回归命令：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider tests/test_astribot_deployment.py tests/test_astribot_open_loop_20260918.py
```

全量重算复现命令（`--output` 必须为不存在的新目录）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m scripts.analysis.recheck_astribot_gripper_clamp_20260918 --source artifacts/astribot_open_loop/20260918_r2/full --output artifacts/astribot_open_loop/20260918_gripper_clamp_full_r2
```
