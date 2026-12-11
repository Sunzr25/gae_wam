# 新下载 Astribot SDK 检查与离线测试

压缩包：`/data/user/mask3dimagewam/astribot_sdk.zip`（1,806,504,331 字节）。独立解压到 `../sdk_audit_20260906_OEy4w5/astribot_sdk`，只提取 README、docs、core、astribot_config 和 examples；不覆盖已有 SDK，不解压 Git 历史，不执行 install.sh。

## 关键发现

新包为 ROS Noetic / Python 3.8 SDK。`core/astribot_api/astribot_client.py:1019` 实现 `get_cameras_calibration_parameter()`，委托 `get_sensor_calibration_parameter("camera")`。

`core/astribot_api/astribot_interface.py:636` 使用 `std_srvs/Trigger` 查询 **`/astribot_sensor_calib_info_server`**。将服务响应的 `message` 解析为 JSON，返回其中的 `camera` 字段。

API 文档与实现说明预期包含 color/depth intrinsics、4×4 extrinsics、5 维 distortions。文档中的 fx/fy 和示例单位矩阵是格式说明，不能作为真实标定。实际数值来自机器人端服务，而非此次找到的本地静态参数文件；文档只展示 head_rgbd 示例，尚不能确认服务当前是否返回双腕或明确其外参父参考系。

之前检查的 `/data/user/astribot_sdk_ros2-master/astribot_sdk/core/astribot_api` 未检出这两个标定读取方法。新包因此补充了一个具体可用的获取途径，而不仅是机器人初始位姿。

## 测试与安全范围

- **10 项离线测试通过**：从新包 AST 取出实际 SDK 方法，使用模拟 ROS 服务测试 camera 请求转发、成功 JSON 解析、无效 JSON、服务失败、超时；另测导出脚本对缺失标定的拒绝和原始响应保留。
- 所有模拟响应均为显式测试 fixture，不写入或冒充真机标定。此结果不证明真实服务在线、三路参数齐全或 3D 已通过。
- 当前默认 Python 为 3.13.12，未发现 rospy；未运行完整 SDK 原生库或在线 FK。README 指定 Python 3.8 / ROS Noetic，不应将离线方法测试写成完整 SDK 运行通过。
- 未创建 `Astribot()`：其 `AstribotInterface.__init__` 会执行 `acquire_control_rights`，不适合只读采集标定。未连接机器人、未发送运动命令、未改 mask/训练队列。

## 下一步：从真实机器人只读导出

脚本：`scripts/analysis/export_astribot_camera_calibration.py`。把它复制到已能访问真机 ROS Master 的 ROS Noetic 主机，在既有 ROS 环境中执行：

```bash
python3 export_astribot_camera_calibration.py --output camera_calibration.json
```

脚本直接查询同一个 Trigger 服务，不构造 SDK 客户端，不申请控制权、不激活相机、不修改参数。保留完整原始 JSON 响应，拒绝覆盖已有输出。服务调用需要该主机具备正确 ROS 环境和网络；本轮没有发起在线调用。

拿到输出后，检查是否包含 head_rgbd、left_wrist_rgbd、right_wrist_rgbd 的实际数值，以及外参方向/父参考系、单位、图像分辨率/去畸变约定。然后用记录的逐帧状态组合外参、做真实图像重投影，才能判断 3D teacher 是否可用。同型号参数可先作为公共候选验证，不将逐台重新标定作为前置硬要求。
