# LIBERO 1,712 条训练数据来源与完整性核对

核对日期：2026-09-06。结论：本地完整使用了 Fast-WAM 发布的四套预处理数据；没有发现下载或解压导致轨迹缺失。1,712 是发布数据本身的规模。ImageWAM 发布模型也声明使用该数据源。无需因这个数字单独重跑所有实验。

## 发布来源

- 官方数据：https://huggingface.co/datasets/yuanty/LIBERO-fastwam
- 本次查询 revision：`ee018b997c430bb12b5bf3c892d744798c5a2f91`。
- 本地下载回执 revision：`117413dc0ca99c7cd64036c4eaa4a316c537d692`。
- 当前数据卡明确写出 v3.0 版本共 1,712 episodes、277,713 frames，且继续提供四个 v2.1 压缩包。本地读取的是后者，未切换为 v3.0。
- 本地根：`/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2`。
- 数据卡称其为 Fast-WAM 专用预处理发布版，环境 MuJoCo 3.3.2；不能将其称为 LIBERO 官方原始数据包。

## 本地与发布包完整性

对四个实际压缩文件计算 SHA-256，与下载回执及官方 API 的 LFS SHA-256 对比，全部一致。顺序读取所有 tar 成员并核对本地存在性和文件大小；全部通过。`info.json`、`episodes.jsonl`、`tasks.jsonl` 与压缩包逐字节一致。检查没有逐帧解码全部视频，也没有对解压后的全部视频做逐字节比较。

| Suite | Episodes / Parquet | Frames | MP4 | Tasks | 每任务轨迹数范围 |
|---|---:|---:|---:|---:|---:|
| Spatial | 434 | 53,229 | 868 | 10 | 36–47 |
| Object | 457 | 67,309 | 914 | 10 | 42–50 |
| Goal | 433 | 52,895 | 866 | 10 | 33–50 |
| LIBERO-10 | 388 | 104,280 | 776 | 10 | 32–46 |
| 合计 | 1,712 | 277,713 | 3,424 | 40 | 32–50 |

四个包均无缺失成员、无大小差异；12 个上述关键元数据文件全部一致。视频数等于轨迹数乘两路相机，不是新增 demonstration。

已验证的发布包摘要：

```text
libero_10_no_noops_lerobot.tar.gz
eb5af5f46d9348f8ba0146cf90de718ce102f261348983c0fd2df08d50dd1059
libero_goal_no_noops_lerobot.tar.gz
a21ae10171535585fb43e6405d9efa09ff38ef34689e4176428ca005af3a39ea
libero_object_no_noops_lerobot.tar.gz
732405d5deaf3019c244bacd3f26c9617f25c871750586c9968747b6cfefedda
libero_spatial_no_noops_lerobot.tar.gz
7c374be75133e1a6779a0e07b9452c16294777be577b89553f1cf5350eafd8f9
```

## 上游预处理：已知与未知

作者在 [issue 33 的回复](https://github.com/yuantianyuan01/FastWAM/issues/33#issuecomment-4250767796) 表示主要进行格式适配，没有特殊额外预处理；[issue 30](https://github.com/yuantianyuan01/FastWAM/issues/30#issuecomment-4250649591) 提到原始 HDF5 和 any4lerobot 等转换参考。

这些回复不能证明每条原始轨迹如何进入发布包。本次检查的公开仓库树、数据卡、上述讨论及本地记录没有给出原始 demo ID 到发布 episode ID 的完整映射或逐条排除原因。因此，不能将数量差异归因于“回放失败”“剔除失败轨迹”或“只删除 no-op”；这些解释目前未经证实。也不能把完整覆盖本地 1,712 条 mask 的审计当作原始数据完整性的证明。

若需要从原始 HDF5 重新生成同一版本，仍需上游转换脚本、输入版本和轨迹映射。此缺口不改变本地与公开发布包一致的结论。

## ImageWAM 与本地方法可比性

[ImageWAM FLUX.2 4B 模型卡](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO) 的 datasets 字段明确引用 `yuanty/LIBERO-fastwam`。[发布训练配置](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/blob/main/config.yaml) 使用四个相同名称的根目录，并记录 batch_size=10、num_epochs=10、seed=42、learning_rate=1e-4。

本地 runs 下已核对 paper repro ImageWAM、GeoEffect λ=.01/.02/.05、2D-only r1/r2、DirectAlign、FullStateAlign 正式及 s500 配置，数据根顺序均为 Spatial/Object/Goal/10，val_set_proportion 均为 0，seed 42、10 epochs。r1 或短训配置存在不代表实验均成功完成。此前训练合同审计进一步记录了 277,713 样本和匹配的 optimizer budget；见 `libero_training_contract_audit_20260831.md`。本次不将这一配置检查扩张为所有历史、其他种子或所有增强策略完全一致的声明。

FullStateAlign 对 ImageWAM 的两份 comparison.json 均 PASS：标准 LIBERO 40×25=1,000，LIBERO-Plus 10,030×1；初始状态及评测 seed 配对一致，两端使用 plain ImageWAM 推理，无 mask policy input。该检查确认配对协议，不代表已重跑或重新审核模拟器全部实现。

## 论文表述与实验决策

可使用的表述：

> We train on the publicly released Fast-WAM LIBERO dataset prepared with MuJoCo 3.3.2, comprising 1,712 demonstrations and 277,713 frames across LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, and LIBERO-10. Our locally retrained ImageWAM baseline and method use the same four dataset partitions. We evaluate on 40 tasks with 25 rollouts per task using paired initial states.

应同时引用 LIBERO、Fast-WAM 数据发布及 ImageWAM；训练轨迹数与评测 rollout 数分开说明。不要宣称使用全部原始 demonstrations，或把不同训练数据/环境的文献分数视为严格配对结果。

当前没有发现本地相对 ImageWAM 声明数据源的缺失，因此不触发“修补漏数据后全量重训”。若论文还要证明对其他数据版本的适用性，可另做最终方法与 baseline 的成对补充实验；它是扩展验证，不是修复已证实的数据损坏。是否需要该实验应结合论文主张，而非仅依据 1,712 这个数量决定。
