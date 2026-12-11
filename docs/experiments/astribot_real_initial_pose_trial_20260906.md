# 真机初始位姿离线试用（2026-09-06）

结论：文件可读且能输入运动学计算，但不能替代动态相机位姿或相机安装标定；本次对照没有解决 3D teacher 的几何不一致。未连接机器人，未写训练几何标签，未改 mask 队列。

## 输入与方法

- `/data/mycroft/lingbot-va-codex/assets/pnp_pose.hdf5`：读取 `joints_dict/joints_position_command[0]`，25 维有限值。
- 同目录 `fold_cloth_pose.hdf5`：同样读取 25 维关节命令。文件另有 34 维 Cartesian command，但本次未把它当相机外参。
- 两份 HDF5 没有关节名、采集批次或标定信息；按 SDK 的 25D 顺序假设与数据状态对应，不能宣称批次已匹配。
- PnP 选完整验证集的 4 个采集根，各取 1 条轨迹、4 对帧，共 16 对；折布选已完成的 `fold_towel_smoke_target_v6`，2 根共 8 对。不是全量精度评估。
- 基准使用真实逐帧关节 state。负对照将每帧换成 HDF5 的固定 reset command。两者均使用相同真机 K 和尚未验证的 MJCF 相机安装先验；调用实际 `TargetGeometryEffectTeacher(enable_3d=True)`，其余默认参数。
- 负对照忽略头腕运动，仅用于测试“套用初始位姿是否解决问题”，不能作为正式标签。若初始位姿仅用于初始化 FK，再赋入全部实测头/躯干/手臂关节，则不会改变这些相机链的 FK 结果。

## 实测结果

| 小样 | 逐帧状态基准 | 固定真机初始位姿负对照 |
|---|---:|---:|
| PnP 有效 3D 对 | 0/16 | 1/16 |
| PnP 质心重投影误差中位数 | 123.23 px | 140.64 px |
| 折布有效 3D 对 | 1/8 | 1/8 |
| 折布质心重投影误差中位数 | 75.11 px | 137.26 px |

重投影误差单位为 256×144 mask 像素；轮廓质心并非严格同名物理点，不是绝对标定精度。折布是非刚体，不能把其 mask 质心变化直接解释为刚体位移。

换成固定初始位姿后，采样帧中三路相机位置相对逐帧基准的变化中位数：PnP **5.18 cm**（P95 41.35 cm），折布 **9.89 cm**（P95 26.74 cm）。这些是两种计算输入的结果差，不是相机位置真值误差。

因此，PnP 多出的 1 个有效对不是“修好了”的证据；它发生在错误的固定相机假设下，且整体重投影诊断变差。两任务维持 **HOLD**。下一步仍应核对真机安装变换、坐标约定、批次对应与时序，不能继续用 reset command 替换记录状态。

入口：`scripts/analysis/try_astribot_real_initial_poses.py`。

原始结果：`artifacts/astribot_real_masks/selection_3000_v3/real_initial_pose_trial/pnp.json`、`fold_towel.json`。报告记录输入路径、采样轨迹、姿态差异及 teacher 各变体指标。
