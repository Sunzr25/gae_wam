# 四任务全量 mask + teacher 代码准备（2026-09-09）

本轮仅准备代码、冻结元数据清单、执行 CPU 测试；没有拷贝全量媒体、生成新 SAM mask、提交 GPU 作业或启动训练。旧 mask、teacher、训练代码及运行任务均未修改。

## 范围

来源 `/data/user/lumo1-sft`，不是之前 1,700 条总预算的小选集，也不是每任务抽 400 条。全量预处理不代表自动把所有轨迹纳入训练；没有把未标注轨迹当作成功轨迹，没有改变既有 train/validation 划分。后续单任务训练仍需明确成功标签及训练/验证清单，并按原始 root/episode 取相应 sidecar。

| 任务 | 源子库 | 全部轨迹 | 帧 / teacher 起点 | 角色 | mask 分辨率 |
|---|---:|---:|---:|---|---|
| 篮球入筐 | 2 | 898 | 194,139 | 篮球，不含篮筐 | 144×256 |
| 叠毛巾 | 2 | 978 | 280,416 | 毛巾 | 144×256 |
| 收纳笔 | 3 | 799 | 320,081 | 笔/画笔 union，不含笔筒 | 288×512 |
| 礼物装盒 | 4 | 1,060 | 352,865 | 礼物、盒子分别导出 | 144×256 |

合计 3,735 条、1,147,501 帧；五个角色 store（礼物两份）。每个 store 都有头部、左腕、右腕三视角。纯 packed mask 约 34.0 GB 十进制，另需源视频、Parquet、teacher 与临时解码空间；这不是总磁盘需求或耗时预测。

## 文件及职责

- `scripts/data/prepare_astribot_four_task_assets.py`：只读元数据建全量清单；显式 `--stage` 才校验/暂存媒体至个人盘。
- `artifacts/astribot_four_tasks_full_v1/plan.json`：原始 root、episode、帧数、固定暂存映射及旧 store 候选。新目录，不覆盖旧 manifest。
- `scripts/mask/reuse_astribot_four_task_masks.py`：只有 profile/role、分辨率、SAM 权重、窗口、门槛等相同，并且 Parquet 与三个视频逐字节相同，才复制旧 mask/valid/confidence/area；记录旧 store signature。候选只按源身份匹配，不按成功率选。不同源盘的同名库不能直接等同。
- `scripts/geometry/export_astribot_full_teachers.py`：复用现有 `TargetGeometryEffectTeacher`，逐轨迹/逐帧起点导出，支持八路分片和逐轨迹恢复。
- `scripts/mask/run_astribot_four_tasks_full_8gpu.sh`：手动入口，五个 store 依次完成 mask、审计、预览、teacher 导出及完整性检查；没有策略训练、模拟器 rollout 或自动提交命令。
- `tests/test_astribot_four_task_assets.py`：CPU 回归。

新 mask 仍调用已使用的 SAM3 v7 cache-only 入口，不改变原 prompts、门槛、分辨率或实例选择策略。旧 v6/v7 复用依据已有 cache-only 等价性验收。没有把礼物盒与礼物混成一个目标，也没有声称 union 笔 mask 或形变毛巾是刚体跟踪。

## teacher 语义与 3D 限制

每个起点 `t` 都保留，未来图像索引为 `min(t+16, length-1)`，与当前 `AstribotBasketballDataset` 一致。导出 `endpoint_clamped`，不再沿用“每轨迹最多 16 个窗口”的诊断采样；最后一帧 identity effect 为零。存储 root/episode 与当前/未来源帧索引，不能按不同数据清单的行号直接匹配。

每轨迹 NPZ 中：

- `values / validity / weights`：12 维；前 9 维为三视角 `du,dv,dlog(area)`，后 3 维目前明确为零/invalid/零权重。
- `candidate_xyz_normalized / candidate_validity / candidate_weights`：可选、独立的未标定 3D 诊断值；xyz scale 为 `[0.2,0.2,0.2]` 米。
- `current_local_frame / endpoint_local_frame`、两个 `*_source_frame`、`endpoint_clamped`。

脚本的 `run` 会同时导出候选 3D：用户提供的真实 K，结合记录关节状态的 FK 和仿真安装先验。没有拟合新外参，没有套用篮球候选外参到其它任务，没有执行 `mj_step`。参考系为 base-fixed；不声称是真实世界度量位移。**外参未验收，3D training admission 仍是 HOLD**。即使 candidate validity 为真，也不能进入训练字段。收纳笔多实例、毛巾形变、礼物遮挡另外保留语义限制。

无效 teacher 只屏蔽辅助监督，不能删除 image/action 窗口。这些是原始各视角坐标系的无空间增强标签；未来训练如果裁剪、翻转、letterbox 或改变视图坐标约定，需要同步变换 mask/K 并重算 teacher，不能直接当作任意增强后的标签。当前代码不改动训练网络，也不声称完成 GeoEffect 真机训练接入。

## 使用

在项目根目录：

```bash
# 元数据清单一致性检查（CPU，已执行）
bash scripts/mask/run_astribot_four_tasks_full_8gpu.sh plan

# 在能读取 lumo1-sft 原始目录的主机上暂存，CPU/I/O；本轮未执行
bash scripts/mask/run_astribot_four_tasks_full_8gpu.sh stage

# 只读检查暂存状态（不启动 GPU）；默认不传参数也是 check
bash scripts/mask/run_astribot_four_tasks_full_8gpu.sh check

# 暂存完成后，提交到分配好的八卡环境；本轮未执行
bash /data/user/mask3dimagewam/maskimagewam/scripts/mask/run_astribot_four_tasks_full_8gpu.sh run
```

输出 `/data/user/mask3dimagewam/data/astribot_four_tasks_full_v1/{sources,masks,teachers,logs}`。

`run` 仅使用分配给它的 `CUDA_VISIBLE_DEVICES` 八卡，不自行找卡、不修改占卡队列、不停止其它进程；同一输出有独立非阻塞锁。它复用源/数据处理环境，尚未做 GPU 性能/OOM 测试，不能给全量完成 ETA。默认 teacher batch=8/GPU，OMP=2；可读的旧完成 store 会复用，未处理 camera slots 继续生成。

权限：入口文件 0644，以 `bash 文件 run` 提交，无需 executable bit。暂存阶段仅对本任务新输出根开放写权限 0777、个人暂存文件设 0644，以支持平台 UID 与本机不同；绝不修改公共数据或旧目录权限。若平台 UID 无权读旧 store，会明确记录并重新生成对应部分，而不是改旧权限。恢复作业仍建议使用同一 UID；新环境必须可读 SAM checkpoint、代码、Python 环境和 FK 模型。

## 本轮验证

- `pytest ... -p no:cacheprovider`：9 passed（2.00 s），覆盖密集/尾部窗口、原 teacher 数值一致、reverse、部分/全部 invalid、NaN 输入、源帧身份、冻结配置恢复、完整性、媒体逐字节复用、候选 3D 隔离。
- 五个历史角色各取一条完整真实轨迹：205 / 253 / 316 / 400 / 400 个起点，全部有限、尾部 16 个 clamped 起点保留、训练 3D 全关闭。只是接口 smoke，不是质量覆盖率认证。
- 真实篮球 mask + FK 的 CPU 20 帧前缀 smoke：有限；打开候选计算前后 2D values/weights/validity 逐项完全相同；候选 3D 有效 0/20，训练 3D 权重总和 0。没有据此挑样、调阈值或宣布标定通过。
- Bash 语法、`plan`/`check`、入口路径可读/目录可遍历通过。
- 当前四任务全量暂存均为 false。旧小选集 mask 已存在，但本轮全量产物尚未生成。
