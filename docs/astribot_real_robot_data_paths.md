# 星尘 Astribot S1 真机数据路径盘点

> 盘点时间：2026-09-05（UTC）  
> 范围：当前机器上可读取、且不在 `/data/user` 个人目录中的星尘 S1 真机数据。

> 2026-09-06 补充：已发现 `user/open_packaging_box`（拆快递 1,519 条）、`user/cover_the_pen_cap`（盖笔帽 9,573 条）和 `user/lumo1-sft` 下折毛巾、收笔、礼物装盒、微波炉等真机任务。新增路径、规模与选集见 [8 类实施报告](experiments/astribot_8task_selection_masks_teachers_20260906.md)。下文旧盘点不包含这些新源，其合计不可当成当前全集。

## 结论

当前可直接访问的星尘真机数据主要有三处，均已转换为 LeRobot 风格的 `Parquet + MP4 + meta` 结构：

| 优先级 | 路径 | 定位 | LeRobot 数据集数 | Episodes | Frames | Videos | 逻辑大小 |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | `/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all` | 大规模 PnP / pretraining 主库 | 55 | 33,122 | 5,076,950 | 99,366 | 约 281.1 GiB |
| 2 | `/data/mycroft/stable_vla_data` | 较新的稳定任务数据 | 7 | 1,852 | 734,203 | 5,556 | 约 36.5 GiB |
| 3 | `/data/mycroft/rldata` | 任务专项 / RL 数据 | 52 | 5,749 | 10,185,743 | 17,247 | 约 356.9 GiB |

三处直接相加为 40,723 episodes、15,996,896 frames、122,169 videos，逻辑大小约 674.5 GiB。该合计没有做跨目录内容去重，因此不能直接当作“唯一轨迹数”。

另有一处配套目录：

- `/data/mycroft/astribot_data`：标签、HDF5 读取/过滤工具、HDF5→RLDS 转换代码和格式说明；它不是大规模训练数据主目录。

当前对以上四处均已验证读权限。它们属于共享区，不建议原地修改；需要生成缓存或派生标注时，应写到自己的工作区。

## 1. 大规模预训练主库

路径：[`/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all`](/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all)

这是目前找到的最大一组通用 PnP 真机数据，也是优先用于预训练或大规模抽样的数据源。

- 55 个独立 LeRobot 数据集目录。
- 批次名前缀从 `0821_...` 到 `0912_...`。
- `robot_type` 为 `S1-stationary`，`fps` 为 30，`codebase_version` 为 `v2.0`。
- 33,122 个 Parquet episode 文件和 99,366 个 MP4；每条 episode 对应 head、left、right 三路视频。
- 各批次 `info.json` 的 `total_tasks` 直接相加为 53,096；该数字未跨批次去重。

一个代表性叶子目录是：

```text
/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all/
└── 0821_pretraining_generalpnp_flexibletorso_s1_10/
    ├── data/chunk-000/episode_000000.parquet
    ├── videos/chunk-000/images_dict.head.rgb/episode_000000.mp4
    ├── videos/chunk-000/images_dict.left.rgb/episode_000000.mp4
    ├── videos/chunk-000/images_dict.right.rgb/episode_000000.mp4
    └── meta/
        ├── info.json
        ├── tasks.jsonl
        └── episodes.jsonl
```

该示例批次包含 353 episodes、71,335 frames、181 条 task 元数据和 1,059 个视频。任务文本包括 `put the small plush strawberry in woven basket`、`put the black coffee in woven basket` 等。

注意：最外层 `pnp_all` 本身不含一套统一的 `meta/info.json`，而是容纳 55 个数据集。若加载器只接受单个 LeRobot repo root，应传入具体批次叶子目录，或先生成一个明确的多数据集 manifest，不要默认把最外层路径当成单库。

## 2. 较新的稳定任务数据

路径：[`/data/mycroft/stable_vla_data`](/data/mycroft/stable_vla_data)

这里有 7 个可读的 LeRobot 数据集，均为 `S1-stationary`、30 fps、LeRobot `v2.0`：

```text
big_basketball/
├── 20251020_big_basketball_1_s1_10
└── 20251020_big_basketball_s1_10

pour_water_new/
├── 20251021_Pour_water_new_1_s1_10_new
└── 20251021_Pour_water_new_s1_10_new

wiping_whiteboard/
├── lerobot_hdf5_output_20260120_Cognition_Wiping_whiteboard_S1_42_1/lerobot_so3_data_30hz
├── lerobot_hdf5_output_20260120_Cognition_Wiping_whiteboard_S1_42_2/lerobot_so3_data_30hz
└── lerobot_hdf5_output_20260121_Cognition_Wiping_whiteboard_S1_42_1/lerobot_so3_data_30hz
```

该目录适合按 `big_basketball`、`pour_water_new`、`wiping_whiteboard` 做任务级实验。其 task 元数据计数合计为 28。

部分 `meta/episodes.jsonl` 仍保留转换前 HDF5 的来源，例如：

```text
/home/user/baifu/data/nas/temp-data/S1_data/Pretraining/demo/
  big_basketball/.../20251020_big_basketball_1_s1_10_episode_115.hdf5
```

但当前环境没有挂载 `/home/user`，所以这只是来源记录，不能作为当前可读的原始数据路径。

## 3. 任务专项 / RL 数据

路径：[`/data/mycroft/rldata`](/data/mycroft/rldata)

这里有 52 个 LeRobot 数据集，内容分为：

- `fold_clothes/init`
- `no08_transferring_test_tubes`：4 个 2026-01 的 S1 批次
- `pack_the_suitcase`：多个 2026-03 至 2026-04 的 S1 批次

整体为 30 fps、`S1-stationary`，元数据版本同时存在 LeRobot `v2.0` 和 `v2.1`。文件包括 5,749 个 Parquet、17,247 个 MP4，另有 `fold_clothes` 使用的 `.pt` / `.pkl` 辅助文件。

这个目录更适合特定任务微调、专项评估或成功率相关实验。不同叶子目录版本不完全一致，合并前应统一读取逻辑和 feature schema。

## 4. 标签、格式文档和转换工具

路径：[`/data/mycroft/astribot_data`](/data/mycroft/astribot_data)

该目录约 98 MiB，主要内容是：

- `labels/0821` 至 `labels/0901`：与部分 PnP 批次对应的标签。
- `hdf5_reader.py`：原始 Astribot HDF5 的读取和检查工具。
- `filter.py`、`filter_wodepth.py`：HDF5 过滤处理脚本。
- `rlds_dataset_builder/`：HDF5→RLDS 的转换代码。
- `DSPv2/`：数据处理相关代码。

有用的现有说明：

- [`README_HDF5.md`](/data/mycroft/astribot_data/README_HDF5.md)
- [`hdf5_structure.md`](/data/mycroft/astribot_data/hdf5_structure.md)
- [`hdf5_reader.py`](/data/mycroft/astribot_data/hdf5_reader.py)
- [`README_ASTRIBOT.md`](/data/mycroft/astribot_data/rlds_dataset_builder/README_ASTRIBOT.md)

该目录中的 `data_structure.txt` 和部分源码曾引用：

```text
/data/mycroft/astribot_data/0901_pretrain_pnp_daxiong_3850_s1_10/hdf5/...
/data/mycroft/astribot_data/astribot_pretrain
```

这两个数据目录当前均不存在，应视为历史记录或旧路径，而不是当前入口。

## 数据格式和主要字段

三处当前可用数据的共同形式是 LeRobot episode 数据：

- 表格轨迹：`data/chunk-*/episode_*.parquet`
- 多视角视频：`videos/chunk-*/<camera-key>/episode_*.mp4`
- 数据集定义：`meta/info.json`
- 任务表：`meta/tasks.jsonl`
- episode 索引与长度：`meta/episodes.jsonl`

主预训练库的代表性 schema 包含：

| 类别 | 字段 | 形状 / 说明 |
|---|---|---|
| 相机 | `images_dict.head.rgb` | RGB，1280×720，HEVC，30 fps |
| 相机 | `images_dict.left.rgb` | RGB，640×360，HEVC，30 fps |
| 相机 | `images_dict.right.rgb` | RGB，640×360，HEVC，30 fps |
| 笛卡尔状态 | `cartesian_so3_dict.cartesian_pose_state` | 34D |
| 笛卡尔动作 | `cartesian_so3_dict.cartesian_pose_command` | 34D |
| 关节状态 | `joints_dict.joints_position_state` | 25D |
| 关节动作 | `joints_dict.joints_position_command` | 25D |
| 语言 | `prompt` / `finegrained_prompt` | token 长度 512 / 128 |
| 索引 | `timestamp`、`frame_index`、`episode_index`、`task_index` 等 | episode / frame 对齐信息 |

原始 HDF5 文档描述的 25 维关节向量由 chassis、torso、双臂、双夹爪和 head 组成；原始 EEF pose 为 xyz + quaternion。转换后的具体字段应以每个叶子目录自己的 `meta/info.json` 和 Parquet schema 为准。

实查发现部分 Parquet shard 还含 `bboxes`、`keypoints`，但对应的 `meta/info.json` 不一定列出这些扩展列。因此需要这些标注时，应直接检查 Parquet schema，不能只依赖 `info.json`。

## 原始数据与当前数据的关系

```text
历史原始 HDF5（采集机器路径，当前未挂载）
                  │
                  ├── HDF5 读取 / filter / 转换工具
                  │   /data/mycroft/astribot_data
                  │
                  ├── LeRobot Parquet + MP4（当前可读）
                  │   ├── /data/datasets/s1_data/...
                  │   ├── /data/mycroft/stable_vla_data
                  │   └── /data/mycroft/rldata
                  │
                  └── RLDS builder（代码存在，是否已有产物需按任务另查）
```

在三个当前数据根目录下没有发现 `.hdf5` / `.h5` 文件。因此，现阶段可直接使用的是转换后的 LeRobot 数据；如果实验必须读取原始传感器 HDF5，需要联系原数据维护者确认 `/home/user/...` 的现行挂载位置或恢复共享路径。

## 明确排除：不是这一路径

[`/data/datasets/star-lerobot`](/data/datasets/star-lerobot) 虽然名称包含 `star`，但内容是 `robotwin/Clean`、`robotwin/Randomized` 等 RoboTwin 数据，属于仿真数据，不是本次要找的星尘真机数据。

同样，个人目录下的 Astribot SDK、ROS2 工程或仿真工程属于代码与机器人描述，不应当作真机采集数据源。

## 使用前的只读检查

列出一个根目录下所有真正的 LeRobot 叶子数据集：

```bash
ROOT=/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all
find "$ROOT" -type f -path '*/meta/info.json' -print | sort
```

检查单个数据集的版本、帧率、feature 和规模：

```bash
LEAF=/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all/0821_pretraining_generalpnp_flexibletorso_s1_10
sed -n '1,240p' "$LEAF/meta/info.json"
sed -n '1,3p' "$LEAF/meta/tasks.jsonl"
sed -n '1p' "$LEAF/meta/episodes.jsonl"
```

正式训练前建议再确认：

1. loader 接受的是单个叶子目录还是多数据集 manifest；
2. 不同目录的 LeRobot `v2.0` / `v2.1` 和 feature schema 是否兼容；
3. train / validation 是否按采集 episode 或批次切分，避免同源转换数据泄漏；
4. 只从共享目录读取，把索引、缓存、统计量和新标注写入自己的目录。

## 统计口径

- 数量来自每个叶子数据集的 `meta/info.json`，统计时间为文首时间。
- 大小是文件逻辑大小（apparent size），不是 NAS 实际占用块数。
- “LeRobot 数据集数”是发现的 `meta/info.json` 数量。
- 跨目录合计未做内容哈希或语义去重，只用于容量和加载规模估算。
