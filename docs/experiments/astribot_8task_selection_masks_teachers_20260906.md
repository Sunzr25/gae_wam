# 星尘真机：8 类选集、Mask 与 Teacher 质检

> 07:55 UTC 后续更新：训练候选池已扩至 **3,000 条，验证 279 条完全不变**，八卡待执行批任务已替换为 v3；本页保留 v2 历史。最新配额、36 小时预算边界和队列见 [3,000 条执行报告](astribot_3000_36h_mask_execution_20260906.md)。

更新：2026-09-06 UTC。当前为**已冻结选集、完成暂存、8 卡生成中**，不是全部 mask 或 teacher 已验收。没有启动策略训练或机器人动作。

## 已选数据

原四类仍为主，占 1,250/1,700 条训练轨迹；加入四类已抽看真实操作过程的任务。所有验证按完整 LeRobot 采集根目录隔离，不再使用旧版根内末尾 20% 划分。

| 任务 | 可见源轨迹 | 训练 | 验证 | 所选 train+val 帧数 | 成功证据 |
|---|---:|---:|---:|---:|---|
| 通用 PnP | 33,122 | 300 | 50 | 50,401 | 无 episode 成功字段；保留待验候选 |
| 篮球入筐 | 898 | 350 | 50 | 85,598 | 无 episode 成功字段；保留待验候选 |
| 转移试管 | 461 | 300 | 59 | 395,831 | `is_episode_success == 1` |
| 拆快递 | 1,519 | 300 | 40 | 642,519 | `is_episode_success == 1` |
| 盖笔帽 | 9,573 | 150 | 20 | 413,971 | `is_episode_success == 1` |
| 折毛巾 | 978 | 100 | 20 | 33,905 | 无 episode 成功字段；保留待验候选 |
| 收笔入笔筒 | 799 | 100 | 20 | 47,700 | 无 episode 成功字段；保留待验候选 |
| 礼物装盒 | 1,060 | 100 | 20 | 40,993 | 无 episode 成功字段；保留待验候选 |
| 合计 | 未跨源去重，不合计 | **1,700** | **279** | **1,710,918** | **869 条源标签成功，1,110 条未获成功标签验证** |

这里匹配的是 LIBERO 的 demonstration 数量级，不是帧数或训练计算量。盖笔帽早期批次通常在一条轨迹中操作多支笔，所选片段较长。源标签成功不等于已经独立人工确认完成，尤其拆快递的抽样结尾尚不能清楚确认内容物已全部取出。

筛选版本：`artifacts/astribot_real_masks/selection_1700_v2`，含冻结的 `plan.json`、每任务 train/validation/pilot 清单和 summary。旧 `selection_1700_v1` 保留，**不再用于本次批处理**。篮球 first200 是当前 350 条训练集的子集。

拆快递整批保留以下三个来源作为验证候选池；从其中均衡取 40 条，其他 episode 也不进入训练：

- `20260421_Cognition_Open_packaging_box_S1_30_1`
- `20260423_Cognition_Open_packaging_box_S1_30_tape_1`
- `20260424_Cognition_Open_packaging_box_S1_42_tape_1`

盖笔帽暂排除名字含 `not_aligne` 及 2026-08 的新批次，避免首版混入尚未确认的不同采集协议。试管保留整个 59 条采集根为验证。PnP 按八类物体均衡，其他任务均按根隔离。根隔离不等于已证明跨根没有内容重复；仅对存在的原 HDF5 来源记录检查了 train/val 交叉。

## 新发现与扩展候选

| 数据 | 路径 | 源规模 | 本轮处理 |
|---|---|---:|---|
| 拆快递 | `/data/user/open_packaging_box` | 18 根 / 1,519 条 | 纳入选集 |
| 盖笔帽 | `/data/user/cover_the_pen_cap` | 72 根 / 9,573 条 | 纳入选集 |
| 折毛巾 | `/data/user/lumo1-sft/fold_towel` | 2 根 / 978 条 | 纳入选集 |
| 收笔入笔筒 | `/data/user/lumo1-sft/penholder` | 3 根 / 799 条 | 纳入选集 |
| 礼物装盒 | `/data/user/lumo1-sft/pack_gift` | 4 根 / 1,060 条 | 纳入选集 |
| 擦白板 | `/data/mycroft/stable_vla_data/wiping_whiteboard` | 3 根 / 494 条 | 候选；原文本为 `do not contain prompt`，需核对并补任务文本 |
| 倒水 | `/data/mycroft/stable_vla_data/pour_water_new` | 2 根 / 460 条 | 候选；物体 mask 不能单独验证液体转移或洒水 |
| 整理行李 | `/data/mycroft/rldata/pack_the_suitcase` | 47 根 / 3,380 条 | 候选；衣物入箱+拉链多阶段，需单独定义角色和完成判据 |
| 微波炉热食物 | `/data/user/lumo1-sft/microwave` | 28 根 / 4,203 条 | 候选；长流程及门/食物/按钮角色未验收 |
| 折衣服 | `/data/mycroft/rldata/fold_clothes/init` | 1 根 / 1,908 条 | 候选；v2.1，单根难做独立采集验证；首版用 v2.0 折毛巾 |

`user/lumo1-sft` 下还存在同批次同规模篮球、倒水数据，未将其当新增独立示范重复纳入。

## 源检查与八卡暂存

只复制选中 1,979 条的 Parquet / 三路 MP4，并保留全部叶子元数据以维持全局索引。逻辑大小 **58.86 GiB**，不是复制整个共享库。原共享数据保持只读。

- 本机：`/data/user/mask3dimagewam/data/astribot_real_selected_sources_v2`
- 八卡：`/data/user/mask3dimagewam/data/astribot_real_selected_sources_v2`
- 重映射清单：上述目录的 `selection/`；`original_root` 保留原来源。
- 每任务有 `*_source_audit.jsonl` 和 `*_ready.json`。

已检查全部所选轨迹的 Parquet 长度、连续帧索引、单调且有限的时间戳、34D 笛卡尔/25D 关节动作状态及有限值、视频帧数头信息和可解码首帧。完整逐帧解码留给 mask 生成器，尚未声称视频全解码通过、控制单位/坐标系/物理安全或部署兼容性已确认。

## Mask 输出与质量扩展门槛

入口：`scripts/mask/run_astribot_selected_8gpu.sh`。结果根为 `/data/user/mask3dimagewam/data/astribot_real_masks/selected_1700_v2`。

先在八卡上每卡运行一个任务的少量根代表试点；每个角色独立存储，不把角色 union 成一个刚体标签：

- PnP：被操作物；篮球：球；试管：可见任务试管集合。
- 拆快递：包装及盖板 / 刀具 / 可见包裹内容物，三个独立角色。
- 盖笔帽：笔帽集合 / 笔身集合，两个独立角色。
- 折毛巾：毛巾；收笔：笔及刷子集合，不含笔筒。
- 礼物装盒：礼物 / 包装盒，两个独立角色。

试管、笔帽和收笔使用 288×512 sidecar，其他任务为 144×256，均保留 16:9。新任务采用 240 帧重叠窗口，试管沿用 160 帧、多锚点管帽框方案。无效帧不当作空背景真值。

试点后逐角色检查：处理完整、至少一视角 frame coverage ≥ 0.6、2D 当前/未来帧对至少一视角覆盖 ≥ 0.5、有限性/恒等/反向一致性检查通过。达标后自动生成该角色的 validation 和 train；不达标的角色保留 `quality-hold`，不扩至整个选集。**这是避免明显失败 prompt 浪费计算的工程门槛，不是人工准确率验收，更不是策略训练准入。**

每个完成的 store 自动写 `audit.json`、`teacher_audit.json`、`preview_first.jpg`。失败角色应优先复查错误实例、遮挡、容器泄漏、细物体遗漏和窗口漂移，不能通过调低置信阈值掩盖。

07:28 UTC 首批实测：新的篮球 2 集试点已完成，2D 抽样至少一视角覆盖 93.75%、至少两视角 90.63%。已看接触图：主要落在篮球，不含篮筐；抓持近景的边界仍需要检查夹爪混入，结尾不可见时 correctly invalid。其他任务尚在生成。

笔帽已出现明确失败：前两条已处理视角中纯文本检出为零。另在首条真实头部帧对 6 种文本做了原图/局部 crop 对照：原图均为零；crop + `pink cap` 检出粉色笔帽但同时混入笔身；手工位置框能命中笔帽，但 SAM 也返回额外夹爪实例，需要像 PnP 那样按框重叠筛选。诊断在 `artifacts/astribot_real_masks/pilots/pen_cap_image_probe_v1`，脚本 `scripts/mask/probe_astribot_pen_caps.py`。手工 crop/框仅针对一张抽查图，**未推广成全库固定框或写入生产标签**。因此笔帽角色仍需自动实例定位与跟踪改进，当前零召回版本不会通过扩量门槛。

## 2D 与 3D Teacher

直接调用项目现有 `TargetGeometryEffectTeacher`，没有用另一套矩计算冒充真实 teacher。每 episode 沿完整时间轴均匀抽 16 个当前/未来帧对，offset 16 帧，不跨 episode、不把末尾 clamp 到同一帧。

报告 2D 分视角有效覆盖、至少一/两视角覆盖、有效权重、质心变化、面积变化与裁剪比例、恒等零效果、正反向反对称误差。覆盖、置信度和 temporal IoU 不等于人工真值准确率；仍需接触图及人工标签抽查。

已有 **v5 试点**的初步结果（不是本次 1,979 条全量结果）：

| 任务 | episodes / 抽样帧对 | 2D 至少一视角 | 2D 至少两视角 | 恒等/反向检查 |
|---|---:|---:|---:|---|
| PnP 根均衡试点 | 55 / 880 | 73.30% | 35.45% | 通过 |
| 篮球根均衡试点 | 2 / 32 | 96.88% | 93.75% | 通过 |
| 试管单集试点 | 1 / 16 | 93.75% | 81.25% | 通过 |

PnP 比篮球明显缺少双视角监督，不能仅凭单个示例推断大规模 teacher 好。PnP 的非主动腕部故意 invalid；集合类 mask、遮挡及相机运动也使上述数字不能直接解释为目标运动精度。

**3D 当前阻塞：缺少对应采集批次的相机几何。** 全部所选 Parquet 没有相机 K/T；相关数据 meta、配套格式文档、SDK/URDF 和部署目录检索未找到可追溯到这些采集批次的有效标定。URDF/末端 pose 不能替代手眼标定，不能借仿真相机或单位矩阵填空。

进一步发现 `/data/user/astribot_eval/script/base/hist_trace.py`（frank/jialongliu 目录也有）提供 `CAMERA_MATRIX_HEAD` 和 `T_HEAD_TO_CAM`，用于头部画面轨迹投影。这是有用的头部标定线索，但没有标明适用采集机器人/日期，也没有双腕 K/手眼变换，**目前不能用于跨 S1_10/30/42 等批次的三视角 teacher**。未把这组常量强行套到真机选集。

需要补齐每个 rig 的内参/畸变或去畸变约定、相机安装/手眼标定、头部及双腕随时间的 world-to-camera 变换、时间同步、单位及批次映射。当前自动报告显式记录 `blocked_missing_calibrated_geometry`、xyz 权重为零、3D accuracy 为 null。用户提供标定后才能运行 visual hull 覆盖、跨视角身份、重投影、时序稳定性和几何扰动检查。没有物体位置真值时仍只能报告几何一致性，不能报绝对 3D 精度。

## 队列与状态

八卡保活 worker：`GM302-6`，PID 30。07:20 UTC 已实际接收并启动：

- 试点：`20260906T072040623930Z__astribot-8task-selected-v2-role-pilots-r2__2fdf`
- 后续批处理及自动 teacher 检查：`20260906T072040742608Z__astribot-8task-selected-v2-masks-teachers-r2__d4c7`

前两次提交因使用当前机器 `/data/...` cwd 而未能在 pod 启动，未执行生成；已用明确 `/data/...` cwd 重新提交。旧 v5 产物和历史任务未覆盖。新 launcher 去除了会残留的进程替换 tee，所有子进程显式 wait。

```bash
bash scripts/cluster/gpu_queue.sh status
tail -n 40 /data/user/mask3dimagewam/data/astribot_real_masks/selected_1700_v2/logs/basketball_pilot.log
```

8 个测试函数（索引、实例 bbox、窗口、角色隔离、根隔离、teacher 帧对边界）在 SAM 环境直接执行通过；该环境没有 pytest，因此未声称运行了 pytest suite。teacher 已在真实 v5 sidecar 上通过有限值/恒等/反向检查。当前仍在生成，不能把队列“运行中”或工程扩展门槛当作全部 mask/teacher 验收完成。
