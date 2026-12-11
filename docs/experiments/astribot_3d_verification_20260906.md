# 星尘真机 3D 验证：当前不放行训练

## 16:46 UTC：真实 mask + 动态仿真安装先验已实际进入 3D teacher，仍不通过

本轮不再只测试“缺少输入时报错”：使用用户真机 K、MJCF 相机安装初值和真实逐帧关节状态，实际调用 `TargetGeometryEffectTeacher(enable_3d=True)`，其余采用默认参数（cycle consistency 默认关闭）。脚本为 `scripts/analysis/diagnose_astribot_3d_prior.py`。结果只写诊断 JSON，不写训练 geometry sidecar。

| 篮球小样 | 训练集批次 | 验证集批次 |
|---|---:|---:|
| 轨迹 / 帧对 | 2 / 16 | 2 / 16 |
| teacher 有效 3D 帧对 | 5/16 | 0/16 |
| 轮廓质心重投影误差中位数（256×144 mask 像素） | 41.70 | 50.37 |
| 独立留出视角质心误差中位数（mask 像素） | 74.19 | 117.22 |
| 三角化质心重新投影落在有效 mask 内的比例 | 2.35% | 5.13% |

训练集小样腕部安装平移扰动 10 mm 后，在 5 个共同有效帧对上，teacher 的 3D effect 变化中位数 12.17 mm、P95 26.50 mm；旋转扰动 1° 后分别为 12.44 mm、23.77 mm。简单交换左右腕相机对应关系仍只有 5/16 有效对，且与原先仅重合 1 对，不构成“交换即可修好”的证据。验证集基准没有有效 3D 对，因此无法用该组估计有效标签的扰动稳定性。

限制：这不是物体 3D 精度测量。轮廓质心并非严格的同名物理点；当前未确认畸变、左右腕各自 K、安装标定与批次对应、图像/状态时间同步。为避免将未确认的底盘字段当世界里程计，诊断固定底盘参考系，得到的是 base-relative effect，不能冒充世界坐标位移。不同采集批次只有各 2 条轨迹，不能外推全部数据。

人工查看验证集第一条的三视角预览后，目标球在主要帧可见且有 mask；但这不能消除上述几何不一致。当前结论是 **安装先验尚不能直接用于正式 3D 监督**，不是 teacher 软件测试失败，也不是绝对 3D 精度为零。定位还需区分相机安装/坐标约定、批次标定与时序偏差。

结果：`artifacts/astribot_real_masks/selection_3000_v3/basketball_train_3d_prior_diagnostic.json`、`basketball_3d_prior_diagnostic.json`。本轮几何及生成器相关测试 **89 passed**。

已在 mask 续跑任务后排队 `20260906T164540548325Z__astribot-after-masks-3d-prior-diagnostics__d4c3`，自动对已完成的各任务验证集 target 做有界小样几何诊断（最多 4 个采集根，每根 2 条，每条 8 对）。缺失或质量 HOLD 的任务会明确报 HOLD；任务成功退出也不意味着标定通过。完整 GeoEffect / ImageWAM 训练仍未启动。

## 08:44 UTC：找到三路仿真安装位姿，可作为真机几何诊断的初值

用户要求从仿真查找初始位姿。已找到模型中的头部、左腕、右腕 **固定相机安装变换**，并在 CPU 上加载实际 MJCF、执行逐帧正运动学；没有启动仿真渲染、连接机器人、写入训练几何标签或调整 mask/训练队列。

### 参数来源与参考系

来源：[MJCF 相机节点](/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/model_with_effector/astribot_s1_model_with_gripper_without_texture.xml:62)。同仓库带纹理版本及 `/data/mycroft/astribot_descriptions/mjcf/astribot_s1_mjcf/model_with_effector/astribot_s1_model_with_gripper.xml` 中也有相同相机定义。

以下是 XML 原始局部位姿，不是世界系外参。位置单位按该机器人模型为米；四元数为 MuJoCo 的 `wxyz`，由模型编译器归一化。MuJoCo 相机局部光轴沿 −Z、上方为 +Y，与常用视觉相机坐标约定不同。[MuJoCo 相机约定](https://mujoco.readthedocs.io/en/stable/modeling.html#cameras)、[四元数约定](https://mujoco.readthedocs.io/en/latest/programming/simulation.html)

| 相机 | 父坐标系 | 局部位置 xyz（m） | 原始四元数 wxyz |
|---|---|---|---|
| `head_rgbd` | `astribot_head_link_2` | `[0.0603, -0.2139, -0.0277]` | `[0.7025, -0.0295, -0.7100, -0.0135]` |
| `left_wrist_rgbd` | `arm_left_tool_cam` | `[0.0114209962, 0.0588820002, 0.0442601188]` | `[0.7031084254, -0.7109134991, -0.0090374201, -0.0126041295]` |
| `right_wrist_rgbd` | `arm_right_tool_cam` | `[0.00772, 0.05592, 0.04319]` | `[-0.7130607010, 0.7006910271, 0.0134937090, 0.0198605394]` |

左右 `arm_*_tool_cam` 相对各自 `astribot_arm_*_link_7` 的变换为平移 `[0, -0.15, 0]`、无旋转；与同名 `arm_*_tool` site 同位置、同方向。因此表中腕部位置可相对 tool 使用，**不能直接当作相对 link_7 的位置**。SDK 的 [右臂配置](/data/user/astribot_sdk_ros2-master/astribot_config/robot_config/astribot_s1/astribot_arm_right.yaml:10) 也记录了同一 tool 偏移。

头部需使用实际 `camera` 节点，不能误用相邻、但位姿不同的空 `astribot_head_camera_base_link` body。

用模型 FOV 和用户给定仿真图像高度计算 `f = H / (2 tan(fovy/2))`：

- 头部 `fovy=51.4175°`、H=720，得到 **747.7324993**，与用户 747.7325 一致。
- 双腕 `fovy=57°`、H=360，得到 **331.518759486**，与用户 331.51875949 一致。

这支持找到了与用户仿真内参相符的模型定义，但不证明当前 Genesis 运行时或真机录像采用了相同安装标定、像素处理与相机命名。

### 转成视觉相机局部坐标后的 4×4 安装变换

定义 `T_parent_from_camera_cv` 将相机坐标变到父坐标系。以下矩阵经 MuJoCo 归一化四元数后计算，展示到 9 位小数；仅用于诊断初值，不是已验收真机标定。

```python
T_head_link2_from_head_camera_cv = [
    [-0.009919054, -0.060939235,  0.998092191,  0.060300000],
    [ 0.022953286, -0.997892173, -0.060698912, -0.213900000],
    [ 0.999687331,  0.022307420,  0.011296902, -0.027700000],
    [ 0.0,          0.0,          0.0,          1.0        ],
]
T_left_tool_from_left_camera_cv = [
    [ 0.999518922, -0.030573787, -0.005212319,  0.011420996],
    [-0.004874491,  0.011113734, -0.999926359,  0.058882000],
    [ 0.030629464,  0.999470724,  0.010959356,  0.044260119],
    [ 0.0,          0.0,          0.0,          1.0        ],
]
T_right_tool_from_right_camera_cv = [
    [ 0.998846958, -0.047233382, -0.008588536,  0.007720000],
    [-0.009413699, -0.017275287, -0.999806455,  0.055920000],
    [ 0.047075871,  0.998734485, -0.017700009,  0.043190000],
    [ 0.0,          0.0,          0.0,          1.0        ],
]
```

转换和逐帧组合顺序为：

```text
T_parent_from_camera_cv = T_parent_from_camera_mujoco @ diag(1, -1, -1, 1)
world_to_camera_cv(t) = inverse(T_world_from_parent(t) @ T_parent_from_camera_cv)
```

固定的是安装变换；头部、手腕和躯干运动后，世界系相机位姿必须逐帧更新。不能把仿真第一帧的世界系相机 pose 套到整条真机轨迹。

### 零关节位姿与运行时包装代码的区别

实际加载的 [主 MJCF](/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml:23) 有 35 维 qpos，默认全部为零；基座固定安装位置 z=0.097、初始 yaw=−1.57 rad。在这个 **MJCF 零关节配置** 下，CPU 正运动学得到世界系相机位置：

| 相机 | MJCF 世界系位置 xyz（m），qpos=0 |
|---|---|
| 头部 | `[-0.02765355, -0.06032523, 1.66855001]` |
| 左腕 | `[0.35880541, -0.01113953, 0.74177578]` |
| 右腕 | `[-0.36081910, 0.00743075, 0.73935554]` |

这些不是已确认的任务 reset/home，也不包含 Genesis 加载实体时设置的 z=0.05 位移，更不是真机 episode 的初始 pose。

另外确实发现了不应直接照搬的仿真包装逻辑：

- [Genesis 相机创建](/data/user/projects/astribot_simulation/src/astribot_envs/astribot_genesis_env.py:177) 中双腕初始位置为 `(3.8, 0, 2.5)`、`(4.2, 0, 2.5)`，是世界系观看位置，不是腕部安装偏移；分辨率/FOV 也不同。该版本的更新函数只更新 head，并直接使用 `head_link_1` 位姿；对应 Genesis 配置 `camera_names: []`。不能据此宣称实际 Genesis 相机运行方式已核实。
- [MuJoCo 图像包装](/data/user/projects/astribot_simulation/src/astribot_envs/astribot_mujoco_env.py:251) 有 resize/上下翻转，[创建字典处](/data/user/projects/astribot_simulation/src/astribot_envs/astribot_mujoco_env.py:314) 还有左右腕名称互换。模型节点、发布流和真实录像的左右/像素方向需分别核对，不能直接继承包装层交换。
- 该文件的 `get_camera_transform` 使用父 body 的局部位置而不是动态相机世界位置，因此本次没有调用它；使用的是 `mj_forward` 后的 `data.cam_xpos` / `data.cam_xmat`。未修改仿真代码。

### 一条真实篮球轨迹的运动学一致性检查

读取所选篮球 `root-001/data/chunk-000/episode_000114.parquet` 全部 **196 帧**；原始采集根为 `/data/mycroft/stable_vla_data/big_basketball/20251020_big_basketball_s1_10`。只读状态，不读取控制命令用于运动学，也没有发送机器人命令。

将 `joints_dict.joints_position_state` 中躯干 4、双臂各 7、头部 2 关节按名称映射到模型，底盘关节置零，在机器人基座参考系比较。移除 MJCF 的 −1.57 rad 初始世界 yaw，保留 SDK [torso 配置](/data/user/astribot_sdk_ros2-master/astribot_config/robot_config/astribot_s1/astribot_torso.yaml:10) 明确记录的 **0.097 m 安装高度**；这不是对轨迹拟合出来的补偿。与 `cartesian_so3_dict.cartesian_pose_state` 的各臂 xyz / 6D 旋转比较：

| 末端 | 位置差均值 | 位置差 P95 | 位置差最大 | 旋转差均值 | 旋转差 P95 | 旋转差最大 |
|---|---:|---:|---:|---:|---:|---:|
| 左臂 tool | 0.79 mm | 2.11 mm | 3.21 mm | 0.212° | 0.698° | 1.030° |
| 右臂 tool | 3.97 mm | 11.60 mm | 16.44 mm | 0.792° | 2.366° | 3.766° |

同一轨迹上，按父 body 逐帧位姿和局部相机安装变换组合，与 MuJoCo 相机世界位置/旋转输出逐元素最大绝对差为 **4.44e-16**，说明变换组合与模型自身一致。

这支持当前关节/tool/基座对应关系可继续用于小样本诊断，但 **不是相机标定误差、物体 3D 精度或全部 143 个采集根的质量结论**；右臂较大的动态差值也不能忽略，原因尚未区分模型差异与状态时间对齐等因素。

**最新结论：不再是完全找不到腕部外参线索；已有三路仿真安装初值和初步运动学对应证据。下一步可用用户真机 K + 仿真安装先验 + 每帧状态，先在篮球真机图像上验证左右视图、光学坐标、重投影和几何一致性。当前尚未运行这一步真实图像重投影/3D teacher 质量验证，因此仍不放行正式 3D 训练，也不将仿真先验伪装成已验证真机标定。** 以下保留此前检查快照。

## 08:27 UTC：用户补充头部与腕部内参

已收到用户提供的以下真机 K。头部消息中多出的一行按粘贴重复理解，采用后面完整 3×3 矩阵；腕部 K 尚待确认是左、右还是两者共用：

```python
K_head_real = [[748.0288, 0.0, 633.3759],
               [0.0, 747.6880, 355.1975],
               [0.0, 0.0, 1.0]]
K_wrist_real = [[323.31, 0.0, 318.715],
                [0.0, 323.31, 181.155],
                [0.0, 0.0, 1.0]]
```

两组矩阵均通过 3×3、有限值、正焦距等结构检查。头部 K 与此前 `hist_trace.py` 常量最大绝对差为 1.6e-5，可由小数位舍入解释。这些检查不是重投影或 3D 精度验证。

用户同时提供了仿真对照：头部 Genesis 的 fx=fy=747.7325、cx=640、cy=360；腕部仿真的 fx=fy=331.51875949、cx=320、cy=180。它们不替代真机参数。

现有源视频头部为 1280×720、腕部为 640×360；仍需确认上述 K 对应相同像素分辨率、裁剪和畸变/去畸变约定，以及适用采集机器。生成较小 mask 后应同步缩放 K，而不是原值直接用于 mask 像素坐标。

**状态更新：现在已有用户提供的头部与腕部内参，不能再说内参完全没有；仍未确认批次对应的安装外参及动态相机位姿，因此尚未生成真实几何 sidecar或放行 3D 训练。** 下一步优先确认篮球批次的 head + 主动腕部相机相对其安装部件的固定 `R,t` / 4×4 T，并与每帧机器人位姿组合。以下保留 08:16 UTC 原始检查快照，原机器审计 JSON 不回写为“通过”。

## 08:16 UTC：原始检查快照

2026-09-06 08:16 UTC。用户要求先验证 3D；本轮没有启动训练、没有关闭 3D 改训 2D，也没有更改正在运行的 mask 队列。

**结论：代码层面的几何计算测试通过，但选集中缺少可追溯的真实相机标定，因此真机 3D teacher 质量尚无法验证。不能把这个状态解释为 3D 精度为零或 3D 已通过。**

## 1. 对选集做了实际检查

入口：[audit_astribot_3d_inputs.py](../../scripts/analysis/audit_astribot_3d_inputs.py)。实测记录：[three_d_input_audit.json](../../artifacts/astribot_real_masks/selection_3000_v3/three_d_input_audit.json)。

逐条读取 3,279 条所选 Parquet 的 schema/footer，覆盖 143 个采集根；检查对应 `meta/info.json`。数据检查使用个人暂存副本，原共享数据保持不变。

| 任务 | 已检查轨迹（含验证） | 采集根 | 检出相机几何列 | 检出深度列 |
|---|---:|---:|---:|---:|
| PnP | 850 | 55 | 0 | 0 |
| 篮球 | 550 | 2 | 0 | 0 |
| 转移试管 | 409 | 4 | 0 | 0 |
| 拆快递 | 540 | 18 | 0 | 0 |
| 笔帽 | 170 | 55 | 0 | 0 |
| 折毛巾 | 320 | 2 | 0 | 0 |
| 收笔 | 220 | 3 | 0 | 0 |
| 礼物装盒 | 220 | 4 | 0 | 0 |
| 合计 | **3,279** | **143** | **0** | **0** |

所有 Parquet 只保留一个 `timestamp` 列，没有独立的每路相机采集时间戳列。这个事实不能证明原视频不同步，但当前转换数据不足以重新核验传感器时间同步误差。

143 个 `info.json` 均未发现相机标定 feature。额外检查了唯一的 `meta/extra_data.json`（PnP 暂存 `root-009`，3,944,674 字节）：内容是语言/子任务推理扩展，没有几何 key。现有 `pandas`/`huggingface` Parquet 元数据类型不是独立相机标定文件。

上述“未发现”限定于所选数据与本次检索范围，**不代表共享盘或采集端绝对没有标定**。原 HDF5 文档有完整头部 pose、各路时间戳等线索，但当前选集来源记录中的 `/home/user/...` 不是当前可读挂载，不能据此声称拿到了原始传感器记录。

## 2. 确实存在标定线索，但只有未关联批次的头部版本

读到了两组独立常量：

- [部署轨迹投影 hist_trace.py](/data/user/astribot_eval/script/base/hist_trace.py)：`CAMERA_MATRIX_HEAD`、`T_HEAD_TO_CAM`。
- [DSPv2 constants.py](/data/mycroft/astribot_data/DSPv2/dataset/constants.py)：`CAM_INTRINSIC`、`T_HEAD_CAM`。其 [预处理代码](/data/mycroft/astribot_data/DSPv2/dataset/preprocess_data.py) 使用头部 RGB-D、完整 head/chassis pose 生成点云，不是三视角 RGB 的无标定重建。

两组 K 几乎相同：fx 约 748.029、fy 约 747.688、cx 约 633.376、cy 约 355.198，消费端为 1280×720 头部图像。两组旋转矩阵行列式均约 1，正交性最大绝对误差分别为 3.33e-16、2.22e-16，矩阵形式本身正确。

两组安装变换平移相差 **0.001813 个源长度单位**，旋转相差 **0.2528°**。DSPv2 点云代码按 `depth_scale=1000` 处理深度；若这些平移以米计，对应约 1.81 mm。差异是版本线索，不是证明其中一组错误，更不能通过任选一组来解决批次映射问题。

两份文件都没有提供对应所选批次的相机/机器人编号、采集日期、双腕 K 与手眼变换，以及 RGB 畸变/去畸变约定。选集目录名还包含 S1_10/11/19/30/42/5/26/45 等不同标记；目录标记不能直接当作已验证硬件序列号。

注意变量方向：`hist_trace.py` 中虽然命名为 `T_HEAD_TO_CAM`，实际使用是 `T_chassis_from_head @ T_head_from_camera`，也就是将相机坐标变到头部，再变到 chassis。接入 teacher 时需要最终 **world-to-camera**，不能按变量名直接传入：

```text
world_to_camera(t) = inverse(T_world_from_parent(t) @ T_parent_from_camera)
```

在共享任务目录、Mycroft 数据转换/DSPv2/机器人描述、相关 VLA 代码和本地 Astribot SDK 配置中没有找到可用于这些采集批次的双腕标定。`astribot_aloha_calibration.yaml` 是关节映射；带 `dynamic_calib` 的 URDF 是机器人模型；两者不是相机手眼标定。SDK 的 `get_cameras_info()` 文档还明确说明当前只支持激活状态，不能把该接口名当作已经提供 K/T。

## 3. 动态外参不能用一组常量替代

每个采集根选一条真实轨迹读取 Cartesian state，共 143 条，用源单位记录运动跨度。143 条左右臂和躯干的位置范围范数都大于 1e-3；头部 yaw 有 112 条、pitch 有 105 条跨度大于 1e-3。这里只检查运动是否存在，不把源数值默认解释为已验证的米/弧度。

当前 34D Cartesian state 中头部字段只有 `head_state_yaw`、`head_state_pitch`，不是完整 head SE(3)。保留的 25D 关节状态可作为恢复头部位姿的输入，但还需要对应机器人运动学、关节/基座约定与时间对齐。

已有 [部署控制代码](/data/user/astribot_eval/script/base/astribot_control_base.py:219) 通过 SDK 的 `get_forward_kinematics` 得到完整头部位姿，证明这里有可参考的恢复途径；本轮仅阅读代码，没有连接机器人或调用控制接口。双腕同样要把每帧末端位姿与对应手眼变换组合，不能将末端位姿直接冒充相机位姿。

## 4. 用真实 mask 测试了完整 3D teacher 的输入要求

对当时已完成的 **7 个角色试点 store**，直接调用项目的 `TargetGeometryEffectTeacher(enable_3d=True)`。优先抽取有两路或三路有效 mask 的真实当前/未来帧对，而不只用空 mask 测试。

例如篮球样本有 3 路有效 mask，PnP 有 2 路；输入仍被真实 teacher 拒绝：

```text
3D effect teacher requires calibrated views;
missing=['current_intrinsics', 'endpoint_intrinsics',
         'current_world_to_camera', 'endpoint_world_to_camera'].
```

这验证了当前输入确实接不上完整 3D teacher，**不是完成了 3D 重建或精度测量**。本轮没有生成假的几何 sidecar；3D accuracy 保持 null。

已有少量 v6 试点中，篮球的“双视角帧对 mask 有效覆盖”为 90.63%，PnP 为 54.69%，礼物目标为 31.25%。这些只是多视角观测条件，不是 3D 准确率。

还查看了 [篮球三视角接触图](/data/user/mask3dimagewam/data/astribot_real_masks/selected_1700_v2/basketball_smoke_target_v6/preview_first.jpg) 与 [PnP 接触图](/data/user/mask3dimagewam/data/astribot_real_masks/selected_1700_v2/pnp_smoke_target_v6/preview_first.jpg)：PnP 的非主动腕部明确 invalid；篮球抓持近景的右腕 mask 在 f=79/118 附近疑似延伸到夹爪，仍需目标边界抽查，不能仅凭高覆盖率通过 3D 标签验收。集合类试管 mask、非刚体毛巾、开箱盖板也不能直接等同于一个刚体实例的位移真值。

## 5. 代码层验证结果

运行以下现有测试，**78 passed，10.98 秒**：

```bash
PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest \
  tests/test_geometric_effect_alignment.py \
  tests/test_target_geometry.py \
  tests/test_target_geometry_sidecar.py \
  tests/test_geometry_aligned_augmentation.py -q
```

覆盖 teacher 几何输入要求、已知相机下的 visual hull、3D 相对位移及不一致抑制、sidecar 读取与相机变换、RGB/mask/K 同步空间增强等。测试中的已知/构造相机仅用于单测，未用于真实数据标签。这证明相关实现通过现有测试，不证明真实星尘相机标定或目标 3D 精度正确。

## 下一步：先用一个篮球批次做 3D 验证

优先选 **篮球 S1_10**，目标单一，先补齐同一批次 head + 主动腕部至少两路的 K、畸变/去畸变约定、手眼变换及其机器人/日期映射；同时提供可恢复动态外参的状态约定或原始 head/arm pose。首次小样本验证无需等全部 143 根标定齐全。

拿到后先做真实图像上的重投影、跨视角目标身份、相机运动补偿后的静止/运动片段一致性，再运行 teacher、报告有效 3D 比例、置信度与几何扰动敏感性。没有物体位置真值时只报告几何一致性，不声称绝对厘米级精度。

**当前结论维持 HOLD；mask 队列继续，完整 GeoEffect 和 ImageWAM 训练均未启动。**
