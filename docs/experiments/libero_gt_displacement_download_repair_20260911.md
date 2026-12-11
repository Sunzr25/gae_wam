# GT displacement 单文件下载修复

本记录补充同日 `libero_gt_displacement_execution_20260911.md` 的早期状态，不覆盖历史失败日志。

## 已定位的故障

原全量导出完成39个任务、1679条轨迹、264308帧；最后一个 `libero_10__03`（两只摩卡壶放到炉灶）因 curl exit 28 下载超时中断。HDF5 文件自身记录完整长度为2061429892 bytes，初次检查实际只有1541077672 bytes。它不是轨迹映射失败。

本次只补最后一个源文件的尾部。长连接续传再次遇到HTTP/2取消/连接关闭，故改为4路、每块8MiB的有限并行HTTP range下载；每块必须收到206，且Content-Range的起止字节和总长度完全正确。已收到的有效文件前缀保留，不重新下载其他39个任务。分块源文件也保留作为修复产物。

## 修复执行链

1. `scripts/analysis/download_libero_gt_moka_tail_20260911.py`：只完成缺失源文件尾部，不运行模拟器或模型。
2. `scripts/analysis/repair_libero_gt_moka_20260911.py`：复用原 `extract_task`、对象点定义和动作唯一匹配规则，仅提取缺失任务33条轨迹、13405帧；其余39任务不再推进模拟器。合并已有数组，检查全量有限值和与原teacher完全相同的episode边界。
3. 成功后将旧FAILED completion复制归档，再原子写入READY；不把失败改成成功但跳过数据。
4. 仅在READY之后重新提交此前获批的唯一34720-step GT控制实验，使用原冻结代码包、原配置和原基础初始化；不提交新评测或其他实验。

原导出器只增加显式 `source_hdf5` 参数以复用已经下载的文件；未改变提取计算。生产模型代码、冻结训练包、训练loss权重、validity、confidence、采样和初始化流程均未修改。

## 科学解释不变

仍是小样本验证后的 **simulator-reproduced displacement**，不是找回预处理时保存的物体GT。仍保留原reconstructed teacher的3D有效support，仅替换3D位移值。固定物体参考点/多目标等权平均与可见mask质心不完全相同，因此不能预设为性能上界。

Grounding-only seed43的统计报告在独立目录，未用其结果调本实验的配置。

最终完成状态以GT目录的 `completion.json` 和训练目录的实际日志为准；启动入口标记不等于已完成第一个训练step。

## 修复完成与重新入队

2026-09-11 12:08 UTC：补齐源文件为2061429892 bytes；缺失任务33条轨迹全部唯一匹配，13405帧提取耗时216.04秒。全量合并通过40任务/1712条/277713帧、有限值和原teacher episode边界检查，状态已为 `READY`。原39任务文件时间戳未变；没有第二轮全量模拟器核验。

旧失败 completion 保留为 `artifacts/libero_gt_displacement_full_20260911_r3/completion_failed_download_20260911.json`；旧训练入口失败状态保留为 `artifacts/reports/libero_gt_displacement_training_20260911/launch_status_failed_download_20260911.json`。

12:09:03 UTC：唯一训练重新入现有八卡队列，ID为 `20260911T120903712617Z__libero-gt-displacement-repaired-34720-20260911__ad12`。没有覆盖/重启旧的失败队列条目，没有提交其他实验。

队列日志：`artifacts/gpu_queue/logs/20260911T120903712617Z__libero-gt-displacement-repaired-34720-20260911__ad12.log`。

12:11 UTC核对：GM302-6的8卡worker已于12:09:04接单，冻结包校验、GT sidecar及训练配置前置检查全部通过。实际训练日志已出现模型初始化和各rank数据metadata加载；截至本次读取尚无第一个训练step/loss，不能将“已接单/初始化”写成“已验证首batch有限”。

实际训练日志：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r1/logs/train.log`。
