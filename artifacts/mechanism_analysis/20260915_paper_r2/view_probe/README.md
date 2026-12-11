# 固定状态视角干预：准备状态，不是实验结果

已按共同示范元数据锁定80状态（40任务×contact onset/active manipulation各1），未按输赢或模型输出筛选。原始索引保存了状态恢复成功的诊断值，但这些值不是完整状态文件。

选定状态中找到独立 snapshot 文件的数量：0。geometry.npz 是内外参等相机信息，action_chunk.npy 是模型预测块，均不能冒充完整 simulator snapshot。可复用 scripts/analysis/run_future_action_targeted_replay.py 的 demo-frame 恢复逻辑，但不能直接运行该脚本：它还会做未来图像生成、动作执行和重复核对，不符合本 probe 的范围。

需要先补齐：当前版本的共同状态恢复、官方相机位姿配置、四模型正式 action-only 调用接口与明确GPU分配。不能靠旧12次 Figure3 补录预算或可见GPU自动开跑。实际动作量需核实controller标度后再标米/弧度，网络输出不能直接当物理位移。

先8状态做技术验证（计入80），正确后才扩展。无新结果，不生成空白占位机制图或模拟数据图。
