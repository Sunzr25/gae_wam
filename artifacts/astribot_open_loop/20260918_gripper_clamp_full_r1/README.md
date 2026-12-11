# 真机开环输出：夹爪限幅复测

对已有预测的绝对夹爪值统一限幅到 [0,100]，不是重新运行模型或机器人。原始结果未覆盖。

准确率：两个手臂同时满足位置误差 ≤2cm、旋转误差 ≤10°，两个夹爪误差 ≤10；汇总所有有效预测步。

|任务|方法|夹爪 MAE 原始→限幅|开环准确率 原始→限幅|动作段拒绝率 原始→限幅|
|---|---|---|---|---|
|basketball|imagewam|1.9958 → 1.8573|65.1140% → 65.1550%|98.09% → 0.00%|
|basketball|geoeffect|1.9964 → 1.8538|65.5383% → 65.5845%|98.01% → 0.00%|
|fold_towel|imagewam|3.6547 → 3.4454|60.1764% → 60.1893%|89.84% → 0.00%|
|fold_towel|geoeffect|3.6683 → 3.4503|60.0917% → 60.1015%|90.52% → 0.00%|
|penholder|imagewam|2.7142 → 2.4645|56.6193% → 56.6287%|92.48% → 0.00%|
|penholder|geoeffect|2.7043 → 2.4575|56.3672% → 56.3825%|93.30% → 0.00%|
|pack_gift|imagewam|3.3683 → 3.1535|61.3595% → 61.3659%|88.99% → 0.00%|
|pack_gift|geoeffect|3.3212 → 3.0846|61.4034% → 61.4102%|92.77% → 0.00%|

接口检查通过不代表物理执行安全或任务成功。限幅只修正边界，不改变手臂轨迹或重新拟合模型。

完整预测查询数：121918；逐标量接口检查次数：2396。
历史指标回归：360 行；四任务两方法配对身份、其他动作维度和输入 GT 均保持不变。

复现（需指定不存在的新输出目录）：
```bash
/data/user/mask3dimagewam/.target3d_venv/bin/python -m scripts.analysis.recheck_astribot_gripper_clamp_20260918 --source artifacts/astribot_open_loop/20260918_r2/full --output artifacts/astribot_open_loop/20260918_gripper_clamp_full_r1
```

明细：before_after_summary.csv、all_metrics.csv、per_episode_checks.csv、source_manifest.json、validation_report.json。
