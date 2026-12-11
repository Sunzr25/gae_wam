# 星尘真机数据 Mask 生成方案与首轮试点

> 最新（07:55 UTC）：3,000 条训练候选与原 279 条验证已完成暂存，扩容版 mask 已进入现有八卡占卡队列，正在执行的 v6 角色试点不打断。笔帽零召回角色 hold，3D 仍缺标定。见 [3,000 条执行报告](experiments/astribot_3000_36h_mask_execution_20260906.md)；下文保留历史流程。

> 状态：2026-09-06 07:20 UTC，已启动 8 类选集 v2 的多角色试点，之后按质量门槛自动处理固定选集。最新范围、队列及 2D/3D 结果见 [实施报告](experiments/astribot_8task_selection_masks_teachers_20260906.md)。下文为 v5 流程与历史试点记录；3D 尚缺真实标定，未验收。

## 结论

当前可访问的三组星尘真机 LeRobot 数据都没有可直接训练使用的 mask 字段或 mask sidecar。通用 PnP 的 Parquet 中有 `bboxes` / `keypoints` 扩展列，可以作为 SAM3 的头部相机先验；篮球和转移试管没有同类标注，需要从 RGB 自动生成。

建议统一生成“任务目标物体 mask”，不把机器人、容器或目的区域混入目标：

| 数据 | Mask 语义 | 当前策略 |
|---|---|---|
| 通用 PnP | 当前被操纵的物体 | 任务名词 + 头部 bbox；仅处理置信判定出的主动腕部 |
| 篮球入筐 | 橙色玩具篮球，不含篮筐 | 细粒度颜色/外观别名 + 多时刻候选 |
| 转移试管 | 当前画面中可见的任务试管，不含试管架和夹爪 | 青色管帽定位试管组 + 短窗 SAM3 + 多锚点融合 |

这里最重要的取舍是：mask 代表“动作作用对象”，而不是把语言中出现的所有实体都做成前景。这样和 ImageWAM 的目标条件最一致，也减少目的容器大面积前景带来的捷径。

## 数据范围

| 优先级 | 数据根目录 | 叶子库 | Episodes | Frames | 相机 |
|---|---|---:|---:|---:|---:|
| 1 | `/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all` | 55 | 33,122 | 5,076,950 | 3 |
| 2 | `/data/mycroft/stable_vla_data/big_basketball` | 2 | 898 | 194,139 | 3 |
| 3 | `/data/mycroft/rldata/no08_transferring_test_tubes` | 4 | 461 | 507,880 | 3 |

更完整的数据路径说明见 [astribot_real_robot_data_paths.md](astribot_real_robot_data_paths.md)。共享数据根目录只读，所有派生 mask 均写到个人工作区。

## 相比旧流程的质量增强

1. 输出采用 `144×256` 的 16:9 mask，而不是把真机宽画幅强行拉成 `128×128`；小球、细试管和腕部近景的边缘保留更好。
2. 通用 PnP 不只依赖文本。先用场景内物体两两距离变化抵消头部相机整体运动，再选出被搬动物体的 bbox track，bbox 只用于实例消歧，最终边界仍由 SAM3 产生。
3. 双腕画面不会无条件同时做 mask。根据指令或左右夹爪运动判断主动手，确定的非主动腕部写成显式 invalid，避免同类静态物体污染训练。
4. 篮球使用“小橙色玩具篮球 / 橙色条纹玩具球 / 玩具篮球”别名竞争，选择同一物理目标，不把篮筐并入。
5. 透明试管纯文本检测实测为零召回，因此先用 HSV + Hough circle 找青色管帽，并由管帽向下扩展、合成一个试管组 box。单帧验证可完整分出四支试管而不包含试管架。
6. 试管 episode 接近 1,000 帧，采用 160 帧窗口、48 帧重叠。窗口内多个时间锚点的有效轨迹按帧取高置信结果融合；相邻窗口按内部优先级拼接，并记录重叠区 IoU。头部相机要求至少发现 3 个管帽，腕部相机允许从 1 个可见管帽建框。
7. 每帧同时保存 `valid`、`confidence` 和 `area_ratio`。未过门槛的像素清零，不能混入其他目标的 union。
8. sidecar 使用可恢复的 `packed_frames_subset_v1`：保存源帧映射、episode 边界、处理位图、prompt 统计、生成配置和 checkpoint provenance，可以断点续跑并阻止不兼容配置误续跑。

## 已完成试点

| 任务 | Episode | 总有效率 | 至少 1 视角 | 至少 2 视角 | 视觉结论 |
|---|---:|---:|---:|---:|---|
| 通用 PnP | 1（151 帧） | 58.72% | 100% | 76.16% | 头部和主动右腕目标正确；非主动左腕显式 invalid |
| 篮球入筐 | 1（262 帧） | 90.97% | 100% | 100% | 三视角均跟踪篮球，没有把篮筐并入 |
| 转移试管 | 1（953 帧） | 生成中；head 92.55% | head-only 92.55% | 等待双腕 | head 已通过长序列数值与接触图抽查；等待双腕 |

PnP 的总有效率不能直接和篮球横比：其分母包含被故意置为 invalid 的非主动腕部。更有意义的是头部 100%、主动右腕 76.16%，且每帧至少有一个有效视角。

试管 head 的阶段性审计为：882/953 帧有效，连续帧 IoU 中位数 0.938、P05 0.643，IoU < 0.25 的相邻帧占 1.25%；9 个窗口的重叠区 IoU 中位数为 0.644。接触图中 mask 落在透明管体和青色管帽，没有把蓝色试管架或夹爪大面积并入。该数字只是已完成的 head，相机总结果需等双腕写完后再汇总。

试点产物：

- `artifacts/astribot_real_masks/pilots/pnp_v2_ep000`
- `artifacts/astribot_real_masks/pilots/basketball_v2_ep000`
- `artifacts/astribot_real_masks/pilots/test_tubes_v5_ep000`

## 8 卡运行与输入暂存

保活 worker `GM302-6` 可见 8 张 A800 80GB，但该 pod 没有挂载公共真机数据盘；它只共享个人盘 `/data/user`。因此没有复制全量数据，而是把 root-balanced 试点所需的 `meta`、episode 0 Parquet 和三路 MP4 暂存到：

```text
/data/user/mask3dimagewam/data/astribot_real_pilot_sources_v1/
├── pnp/          # 55 episodes，8,613 frames，约 510 MiB logical
├── basketball/   # 2 episodes，467 frames，约 22 MiB logical
└── test_tubes/   # 4 episodes，4,255 frames，约 151 MiB logical
```

暂存集与原始根目录逐叶子一一对应，只用于质量门禁；原始公共数据保持只读。2026-09-06 04:47 UTC 已启动任务 `20260906T044745455164Z__astribot-mask-pnp-basketball-pilot-root-v5__f95f`：PnP 使用 8 shard，完成后自动处理篮球。输出为：

- `/data/user/mask3dimagewam/data/astribot_real_masks/pnp_pilot_root_v5`
- `/data/user/mask3dimagewam/data/astribot_real_masks/basketball_pilot_root_v5`

试管 root-balanced 批量任务要等当前 953 帧长序列 pilot 的数值审计和可视化通过后再入队。

## 质量门禁

正式全量前按以下顺序推进：

1. 每类先完成代表性 episode 的数值审计和可视化抽查。
2. 通用 PnP 再做 one-episode-per-root 的 55 库均衡试点，覆盖左右手、小物体、反光/透明物体和重复同类物体。
3. 篮球和试管各做 one-episode-per-root 试点，确认不同采集批次的颜色、相机曝光和任务布局没有域偏移。
4. 只有错误实例、容器泄漏、窗口漂移和有效覆盖都达标后才启动 full；invalid 样本在训练时必须由 `valid` 屏蔽，不能当成全零背景监督。

审计包括：处理完整率、分相机有效率、mask 面积百分位、连续帧 IoU、多视角覆盖、窗口重叠 IoU、bbox/管帽先验接受率，以及人工 contact sheet。连续帧 IoU 只在同一 episode 内计算，不跨 episode 拼接。

## 运行入口

根目录均衡试点：

```bash
CUDA_VISIBLE_DEVICES=0 PROFILE=pnp MODE=pilot_root \
  scripts/mask/run_astribot_sam3_collection.sh

CUDA_VISIBLE_DEVICES=0 PROFILE=basketball MODE=pilot_root \
  scripts/mask/run_astribot_sam3_collection.sh

CUDA_VISIBLE_DEVICES=0 PROFILE=test_tubes MODE=pilot_root \
  scripts/mask/run_astribot_sam3_collection.sh
```

在保活 8 卡 worker 中运行已经验收的 PnP 与篮球试点：

```bash
bash scripts/mask/run_astribot_sam3_pnp_basketball_pilots_8gpu.sh
```

2026-09-06 更新：按约 1,700 条训练预算，停用 `MODE=full`。通过质量门禁后使用 `MODE=selected SELECTION_MANIFEST=<train或validation.jsonl>`，仅处理明确选集。当前候选清单在 `artifacts/astribot_real_masks/selection_1700_v1`；候选还需道具兼容性和视觉抽检。脚本根据 `CUDA_VISIBLE_DEVICES` 自动分 shard。8 卡 pod 无公共源数据挂载，正式运行前需暂存选集并同步清单中的 root 路径，不能将旧 episode-0 暂存集用于此清单。

单独审计或渲染：

```bash
python scripts/mask/audit_astribot_mask_store.py \
  --mask-store <MASK_STORE> --require-complete \
  --output-json <MASK_STORE>/audit.json

python scripts/mask/render_astribot_mask_store.py \
  --mask-store <MASK_STORE> --output <MASK_STORE>/preview.jpg
```

## 训练接入注意事项

- 多个 LeRobot 根目录必须保持和 mask manifest 中 `dataset_roots` 完全相同的顺序。
- 这类多根拼接 sidecar 应使用全局数据集采样位置 `idx`，即 `sidecar_index_key: idx`；不能用每个叶子库都会重新从零开始的本地 `index`。
- processor 必须同时读取 mask 与 `valid`。不完整 subset 中未覆盖的 source frame 也应被视为 invalid。
- train / validation 按采集 episode 或批次切分，不能把同一采集序列的邻近片段拆到两侧。

## 算力判断

交互环境可用一张 A800 80GB，另有一个保活的 8×A800 80GB worker。公共真机盘未挂载到 8 卡 pod，所以 root-balanced 试点从上述个人盘暂存集读取。通用 PnP 全量约 507.7 万帧、三视角，即使 8 卡也不建议在 55 根试点完成并抽检前启动。篮球和试管规模小得多，但试管需要多窗口、多锚点，实际耗时应以本轮 953 帧试点的测量结果外推，而不是只按原始帧数估计。
