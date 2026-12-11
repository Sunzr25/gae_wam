# GT displacement：小样本通过，已接入全量导出后自动训练

状态记录时间：2026-09-11 08:53 UTC。下列是本次执行记录，不覆盖此前准备阶段报告。

## 当前结果与自动执行条件

固定抽取 LIBERO-Spatial 第一个任务的发布版 episode 0、1、2，共275帧：

| 发布 episode | 唯一匹配的原始 demo | 帧数 | 复现关节最大误差/rad | 末端位置最大误差/m |
|---|---|---:|---:|---:|
| 0 | demo_0 | 98 | 1.192e-7 | 5.884e-8 |
| 1 | demo_1 | 84 | 1.190e-7 | 5.851e-8 |
| 2 | demo_10 | 93 | 1.189e-7 | 5.816e-8 |

每条固定抽8帧、两相机，共48张数值图像比较，RGB MAE为2.10–5.64/255。
人工查看提起、搬运、放下阶段的3组并排图，目标位置/阶段对应；图像不是逐像素相等。
没有按结果换 episode，没有把 demo 编号顺序当成映射。

原始 HDF5 中的逐帧机器人状态不能直接当成当前发布帧状态。通过的是：原始初始完整状态 + 当前 MuJoCo3.3.2/robosuite1.4.0 + 10步settling + 相同过滤后动作的复现。
因此标签准确称为 **sample-validated simulator-reproduced displacement**，不是找回了Fast-WAM预处理时保存的物体GT。
小样本数值与图像一致不等于证明全量原物体轨迹逐点完全相同；按用户要求不增加全量回放核对。

全量导出已启动，4个CPU进程并行下载/提取。每条训练轨迹必须唯一匹配完整过滤后动作序列，然后只执行一次提取物体位置所需的模拟器状态推进，不做新的图像渲染、策略rollout或第二次全量验证。
首个任务已导出45条、4486帧。当前进度以独立任务结果文件为准：

`artifacts/libero_gt_displacement_full_20260911_r3/tasks/`

只有全部40任务、1712条、277713帧映射完成且输出有限、episode边界与原teacher一致，完成标记才会为`READY`。
任何真实映射/导出错误会标为`FAILED_SKIP_EXPERIMENT`，排队的训练入口据此退出，不改数据、不筛失败轨迹、不回退重建标签、不自动重试。

## 已接入的八卡队列

任务ID：`20260911T085158856574Z__libero-gt-displacement-after-export-34720-20260911__44e6`

GM302-6上的现有八卡worker已于08:52:00接单。日志确认冻结包校验通过，**当前只等待CPU导出完成，没有加载GPU模型，没有开始训练step**。
导出成功即自动进入唯一的一条34720-step正式训练；不需要用户再次提交。
等待上限6小时；不完整/失败不启动。开始前还要求八卡可见及220GiB可用磁盘，资源不足也不会清理或终止其他任务。

入口：`scripts/flux2/run_libero_gt_displacement_34720_8gpu_20260911.sh`

已在队列中，**不要重复提交**。它拒绝覆盖或自动resume已有run。
输出：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r1`

## 训练公平性与实际差异

实际母实验仍是主表2D+3D的`libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1`，最终`step_034720.pt`；不是Grounding-only/FullAlign/ImageWAM续训。

有效配置diff只有：输出目录、wandb名称、新增GT侧文件路径。保持seed42、相同基础初始化、Qwen512、mask-disabled、10epochs/34720steps、global batch80、bf16、原优化器/LR、原始image/action loss。
正常计算原V1 teacher后，仅在原有效3D维度替换`(p(t+16)-p(t))/0.2m`，2D标签、validity、confidence、cycle gate、noise权重、归一化、两侧grounding和agreement=.5均保留。ranking仍为0。
读取使用loader实际返回的global sample index，包含原有重试；episode末尾按原teacher方式截断，不跨轨迹取终点。

固定点定义：普通物体使用body origin；抽屉使用活动link origin；微波炉门使用XML门碰撞盒中心的固定局部点；炉灶旋钮使用活动link中心（纯旋转可以产生正确的零平移）。多目标任务采用预先固定对象集合的等权平均，不按可见性或结果变权。
这些参考点与可见mask质心不是同一物理点，不能把本实验描述成“仅消除了同一个物理点的数值重建误差”，也不能预设它是性能上界。

公共构造函数与推理函数的AST一致。新reader在训练forward阶段才创建，无参数、无随机抽样；不改变初始化RNG消耗。未重新实例化4B模型做hash。仍保留历史8月24日未跟踪源码不能完全复原的provenance限制，不将当前兼容实现说成找回了历史所有代码。

磁盘留存是唯一额外的运行管理差异：维持原每1000step保存（不改训练流程），仅对这个新run自动移除非5000整倍数且不是最新的中间weight；保留每5000步权重、最新weight和最新optimizer state。最终评价仍固定34720，不按结果选checkpoint。
这是为避免35份8.5GiB权重加恢复状态写满目前约410GiB空闲空间；不删除其他run或历史结果。本次截至此状态记录尚未生成/删除任何训练checkpoint。

## 代码隔离、测试与诊断记录

正式改动仅放在`artifacts/launch_bundles/libero_gt_displacement_20260911_r1/code`的冻结副本；没有改共享的ImageWAM、dataset或trainer生产文件。
新增独立GT reader和分析/启动脚本。冻结tar的校验由正式launcher实际消费；新目录/脚本权限已设置为可读/可执行，八卡worker已成功读取冻结包。

CPU回归：**33 passed**，覆盖GT替换、原teacher/head、实际ImageWAM loss装配、梯度、mask无效、NaN/Inf、episode边界和模型构造/推理不变。总loss与直接替换teacher的参考路径一致（测试atol=1e-7），两侧梯度保留、context/teacher不回传。

记录位置：

- `artifacts/reports/libero_gt_displacement_pilot_20260911/fixed_sample_pyav/pilot_report.json`
- `artifacts/reports/libero_gt_displacement_pilot_20260911/sample_gate_passed.json`
- `artifacts/reports/libero_gt_displacement_pilot_20260911/training_integration_tests.xml`
- `artifacts/reports/libero_gt_displacement_training_20260911/training_manifest.json`
- 同目录`parent_child_config_diff.json`、`frozen_code_diff.patch`
- `artifacts/gpu_queue/logs/20260911T085158856574Z__libero-gt-displacement-after-export-34720-20260911__44e6.log`

保留的准备错误记录：首次视频读取器不支持AV1，改用现有PyAV/libdav1d后在同样三条样本完成验证；全量r1/r2在下载前因旧BDDL语言与发布任务名称格式不同退出，改用官方benchmark的文件名任务语言规则后启动r3。这些是脚本准备问题，不能称为真实轨迹映射失败，也没有换样本/改门槛来通过。

截至本记录只启动了CPU数据提取和一条等待导出完成的八卡队列入口。没有启动新评测、第二个训练seed、FullAlign或其他方法；没有停止、重启、修改其他运行任务。
