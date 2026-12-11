# gae_wam — Gae-WAM: Aligning Visual and Action Predictions through Geometric Action Effects

本仓库为 **Gae-WAM** 的研究代码与实验结果归档，可直接阅读、追溯和复现。

**作者**：Zhirui Sun<sup>1,*</sup>、Qin Wan<sup>1,*</sup>、Xulong Bai<sup>1</sup>、Chubin Zhang<sup>1</sup>、Jianan Wang<sup>2</sup>、Yansong Tang<sup>1,†</sup>

<sup>1</sup> 清华大学 · <sup>2</sup> Astribot · <sup>*</sup> 共同一作 · <sup>†</sup> 通讯作者

- Python 包名为 `gae_wam`。历史实验名、结果 JSON 与配置中的 `ImageWAM` / `imagewam` 指基线方法 ImageWAM，为保持实验身份未改名；`EffectWAM`、`GeoEffect/geoeffect`、`2D+3D` 同理保留。
- 代码注释经过精简，保留短说明、版权和工具指令；第三方代码、实验记录与结果 JSON 保持原样。
- 这是可阅读、可追溯的研究归档，不是含模型和数据的一键运行镜像：**不含 checkpoint、基础模型权重、训练数据、teacher/Qwen 张量缓存、原始采集视频和仿真大体积资产**（仅附一段演示视频 `gae_wam_demo.mp4`）。

归档日期：2026-09-25。

## 1. 代码做什么

在 ImageWAM 的图像/动作联合学习框架上加入训练期几何 effect supervision：根据当前上下文和预测图像终点、预测动作分别估计对象变化，用 2D/3D teacher 对两侧进行 grounding，并添加显式 edit–action agreement。训练 mask 只服务于 teacher，不作为当前主方法的策略输入，也不要求推理时预测 mask。

- 图像分支使用预测 clean endpoint 相对当前 latent 的变化，而不是直接把 noisy velocity 当作对象变化。
- 动作分支使用预测 clean action chunk；effect head 是条件差分形式 `f(context, condition) - f(context, 0)`。
- teacher 不回传梯度；当前上下文的 detach、有效维度、confidence 和噪声权重以各次实际 `config.yaml` 和对应代码为准。
- 推理采用 action-only；不运行 geometric teacher、未来图像采样或 effect head。

关键实现：

| 路径 | 用途 |
|---|---|
| `src/gae_wam/models/backbones/imagewam.py` | 主模型、原生损失和附加项的装配 |
| `src/gae_wam/models/backbones/geometric_effect_alignment.py` | 2D/3D grounding、差分 effect head、显式 agreement |
| `src/gae_wam/models/backbones/full_state_alignment.py` | FullAlign 表征空间对齐消融 |
| `src/gae_wam/trainer.py`、`runtime.py` | 训练、配置及运行流程 |
| `src/gae_wam/datasets/` | 数据读取、窗口、归一化及 teacher 接入 |
| `experiments/libero/`、`experiments/robotwin/` | 正式评测入口、任务管理和 policy 接口 |
| `scripts/geometry/`、`scripts/mask/`、`scripts/data/` | teacher / mask / 数据准备 |
| `scripts/analysis/` | 配对统计、机制诊断、attention、素材整理和本次打包工具 |
| `scripts/deployment/` | Astribot action-only 服务、观察处理与离线验证 |
| `tests/` | 对应模块的回归测试；本次没有重新跑 GPU/仿真测试 |

## 2. 从哪里看实验和结果

首先打开 [results/summary.json](results/summary.json)；它是本包统一结果入口。

- [experiment_registry.json](experiment_registry.json)：实际训练 run、已保存的 resolved config、精简版保留的冻结代码子目录。
- [results/libero/formal_runs.json](results/libero/formal_runs.json)：36 组正式 LIBERO/Plus 评测身份、checkpoint 标识、推理协议和包内原始 JSON 路径。
- [results/libero/all_statistics.json](results/libero/all_statistics.json)：逐 eval seed、suite、原始任务、七扰动轴、难度及交叉分组的完整计数，共 3,006 行。
- [完整六方法中文报告](artifacts/reports/libero_six_methods_complete_20260924/LIBERO_LIBERO_Plus_六方法完整结果.md)：详细表格。
- [原始任务×扰动记录](artifacts/reports/libero_plus_effectwam_grounding_records_20260924/records.json)：Gae-WAM / Grounding-only 的 eval seed 42/43/44 记录，历史 method 名未改。
- [results/result_catalog.json](results/result_catalog.json)：所有收录的原始结果汇总 JSON 路径与分类。
- `results/legacy_summary_archive/`：旧实验、中途快照、重复计算和部分结果，仅留档，**不能全部相加作为最终成绩**。
- `experiments_archive/`：实际 run 的配置、归一化统计、完成记录及可找到的 `frozen_code/`。不要用名字相似的模板替代实际配置。
- `artifacts/launch_bundles/`：仅保留轻量 metadata；嵌套 `source.tar` 不在归档内。历史核心源码优先查 `experiments_archive/`。

### 2.1 LIBERO / LIBERO-Plus：正式六方法

这六种方法均为 **training seed=42、最终 step034720**。42、43、44 指 evaluation seed，不是三次独立训练。每方法每 eval seed：LIBERO 1,000 rollouts，LIBERO-Plus 10,030 rollouts。

| 方法 | LIBERO seed42 | seed43 | seed44 | 三 seed 合计 | Plus seed42 | seed43 | seed44 | 三 seed 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageWAM | 980 | 977 | 981 | 2938/3000 (97.93%) | 8078 | 8023 | 8064 | 24165/30090 (80.31%) |
| Gae-WAM (2D+3D) | 982 | 976 | 985 | 2943/3000 (98.10%) | 8152 | 8156 | 8120 | 24428/30090 (81.18%) |
| Grounding-only | 980 | 984 | 981 | 2945/3000 (98.17%) | 8064 | 8118 | 8081 | 24263/30090 (80.63%) |
| DirectAlign | 972 | 982 | 971 | 2925/3000 (97.50%) | 8100 | 8127 | 8133 | 24360/30090 (80.96%) |
| FullAlign | 976 | 981 | 973 | 2930/3000 (97.67%) | 8125 | 8149 | 8056 | 24330/30090 (80.86%) |
| 2D-only | 983 | 970 | 973 | 2926/3000 (97.53%) | 8065 | 8107 | 8115 | 24287/30090 (80.71%) |

表中单 seed 栏是成功次数。七轴 Background、Camera、Language、Light、Layout、Robot、Sensor 全部保留在详细 JSON 和报告中，包括负向项。总体 Gae-WAM 相对 ImageWAM 在 Plus 上高约 0.87 pp；不能因此声称所有轴都提升，也不能从成功率单独推出显著性。

消融含义：

- **Grounding-only**：保留双侧 2D+3D grounding，去掉显式 agreement 的优化贡献；不是删除所有可能的跨分支联系。
- **2D-only**：二维几何监督分支，不加入三维 teacher 分量。
- **DirectAlign**：直接跨分支对齐对照；不能视作双侧共同 teacher grounding 的同义词。
- **FullAlign**：完整状态/表征空间对齐对照，与对象 effect 空间约束不同。
- 具体维度、detach、权重、附加关系项必须读对应 run 配置/源码，不能仅凭上述概念名重建。

共同训练条件：Fast-WAM MuJoCo 3.3.2 预处理 LIBERO，40/40 tasks，**1,712 demonstrations、277,713 frames**；Qwen context=512；10 epoch / 34,720 steps；8 GPU × batch10 × accumulation1，即 global batch80；BF16；基础初始化分别完整训练，非从已训练 ImageWAM 续训；LR 1e-4、cosine、weight decay0.01；image/action loss 权重 0.5/1.0。主 Gae geometry 全局权重0.02，edit/action/agreement 为1/1/0.5。初始化文件、teacher cache 和自动推导的 warmup 等以归档 resolved config 为准。

### 2.2 GT-3D 与 Mask-ImageWAM

| 实验 | train seed | eval seed | LIBERO | LIBERO-Plus |
|---|---:|---:|---:|---:|
| GT-3D displacement | 42 | 42 | 978/1000 (97.80%) | 8189/10030 (81.65%) |
| Mask-ImageWAM | 42 | 43 | 846/1000 (84.60%) | 6286/10030 (62.67%) |

两者均最终 step034720。原始汇总在 `results/libero/additional/`。GT-3D 是利用映射及抽样验证的仿真对象 world displacement 替换重建 XYZ，保持对应 supervision support；不是重新获得全数据每帧未经近似的原始预处理真值，也未全量 replay 核验。Mask-ImageWAM 训练启用 mask 输入/预测；此处评测是已记录的 action-only、`mask_provider=none` 协议，不能把结果解释为提供 oracle mask 时的性能。没有把未完成或停止的 seed 当成完整结果。

### 2.3 RoboTwin 2.0：完整 50-task 结果

以下都是 **clean-only 训练**。Clean/Random 各 50×100=5,000 rollouts；绝不将 6k 开发子集混进完整评测。

| 实验组 | eval seed | ImageWAM / I1 Clean | Gae-WAM / E3 Clean | ImageWAM / I1 Random | Gae-WAM / E3 Random |
|---|---:|---:|---:|---:|---:|
| 原始参数 | 43 | 4101/5000 (82.02%) | 4201/5000 (84.02%) | 858/5000 (17.16%) | 738/5000 (14.76%) |
| I1 vs E3，30k | 42 | 4010/5000 (80.20%) | 4072/5000 (81.44%) | 666/5000 (13.32%) | 651/5000 (13.02%) |

E3/I1 的 Clean/Random 等权平均分别47.23%/46.76%；E3 在 Random **低0.30 pp**，不删负结果。原始参数和调参结果 eval seed 不同，不能据上表把差值归因于调参。

E3/I1 实际配置：30k scheduler + 30k 完整基础初始化训练；2,500 条 clean demonstrations，2,475/25 train/validation；8 GPU × batch12 × accumulation4 = global batch384；BF16；action/proprio LR1e-4、video LR3e-5；warmup1500 + cosine；Qwen context128（不同于 LIBERO512）。E3 geometry global0.01、agreement0.25、ramp1500；I1 不启用几何附加监督。6k 开发版本保持30k scheduler horizon，但只训练6k；完整30k未从缺 optimizer state 的6k checkpoint强行续训。

完整细分见 [任务类型报告](artifacts/robotwin_e3_i1_task_types_20260923_final/report.md)、[E3/I1 JSON](results/robotwin/e3_i1_seed42.json)、[原版 seed43 JSON](results/robotwin/original_seed43.json)。E0/E1/E3 6k 快照、E1 30k eval43 分片和其他旧摘要单独留档。历史 RoboTwin expert admission 会影响实际接受的场景，同 eval seed **不保证逐 episode 严格配对**；这些数值是描述性结果，不是训练 seed 方差估计。

### 2.4 Astribot 真机数据实验

保留篮球入筐、叠毛巾、收纳笔、礼物装盒的 ImageWAM/Gae-WAM **8 个独立单任务模型**训练代码、配置和开环结果；也保留后续毛巾重训和 PnP 混训的现有配置/记录，不把只有配置的实验称为已验证成功。

| 任务 | demonstrations | train / held-out |
|---|---:|---:|
| 篮球入筐 | 898 | 848 / 50 |
| 叠毛巾 | 978 | 928 / 50 |
| 收纳笔 | 799 | 749 / 50 |
| 礼物装盒 | 1060 | 1010 / 50 |

首版协议：每任务30k、training seed42、global batch64、BF16；action/proprio LR5e-5、video LR1e-5；warmup500 + cosine；Qwen512；head + 左右 wrist 三相机；34D状态/动作、horizon16。准确数据路径、窗口、统计和 teacher 定义见 [真机协议文档](docs/experiments/astribot_real_experiments_summary_20260918.md) 及实际 run 配置。

开环 summary 在 `results/astribot/open_loop/`；原始/限幅后对比及部署检查在 `artifacts/astribot_open_loop/`、`artifacts/astribot_deployment_validation/`。位置/旋转/夹爪容差准确率**不是闭环任务成功率**。FK 近似 3D teacher 未通过完整标定认证；设备侧 controller/碰撞/SDK 验证不足，不能从离线有限性检查宣称已获准真机安全执行。此包没有可靠的四任务实机成功率主表。

### 2.5 机制分析、可视化及限制

保留已有 paired statistics、16-step object-consequence diagnostics、320-state audit、attention 与闭环素材整理代码及轻量分析表。`artifacts/mechanism_analysis/`、`artifacts/mechanism_effect_validation/` 和对应 audit 是独立诊断，不能替代闭环主表。

16步预测/执行诊断中并非所有指标都有优势；置信区间跨零和不利结果均保留。teacher-conditioned reconstruction 与从噪声自由采样的预测不能混称；具体来源看各次 manifest。Attention 是可视化，不是因果解释。为避免包过大，本包不含逐帧素材、原始长视频和 attention arrays（仅附一段演示视频）；需要原始素材时另行获取。

## 3. 如何使用代码

### 离线阅读与核验（不需要 GPU、checkpoint 或数据）

```bash
unzip gae_wam.zip
cd gae_wam
python scripts/analysis/verify_gae_wam_archive_20260925.py --root .
python -m json.tool results/summary.json
```

### 配置和启动入口

下面是**源代码入口清单，不是此归档会自动执行的队列**。迁移机器后先改外部路径、独立输出目录、GPU/渲染环境；历史 wrapper 带有本地默认绝对路径，有的检查冻结 source bundle。不要直接执行到已有 run 上。

| 实验 | 训练入口（`scripts/flux2/` 下） | 评测入口/说明 |
|---|---|---|
| LIBERO ImageWAM | `submit_libero_imagewam_paper_repro_8gpu.sh` | `run_eval_libero_imagewam_paper_repro_full40_8gpu.sh` / `run_eval_libero_plus_imagewam_paper_repro_full10030_8gpu.sh` |
| LIBERO Gae-WAM | `run_libero_geoeffect_paper_matched_10epoch_8gpu.sh` | `run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh` / 对应 Plus 脚本 |
| Grounding-only | `run_libero_grounding_only_34720_8gpu.sh` | `run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh`；seed44 remaining 是恢复工具，不是新完整主评测 |
| DirectAlign | `run_libero_geoeffect_direct_paper_matched_10epoch_8gpu.sh` | 对应 direct paper-matched eval |
| 2D-only | `submit_libero_geoeffect_2d_paper_matched_8gpu.sh` | 对应 2d paper-matched eval |
| FullAlign | `run_libero_full_state_alignment_paper_matched_10epoch_8gpu.sh` | 对应 full-state alignment eval |
| GT-3D | `run_libero_gt_displacement_34720_8gpu_20260911_r2.sh` | `run_eval_libero_gt3d_seed42_both_8gpu_20260912.sh` |
| Mask-ImageWAM | `run_libero_mask_imagewam_seed42_34720_8gpu_20260913.sh` | `run_eval_libero_mask_imagewam_seed43_8gpu.sh` |
| RoboTwin E3 / I1 | `submit_robotwin_h_e3_full30k_8gpu_20260920.sh` / `submit_robotwin_h_i1_full30k_8gpu_20260920.sh` | `run_eval_robotwin_{e3,i1}_30k_seed42_shard{1,2,3,4}_8gpu_20260921.sh` |
| 真机四任务 ImageWAM | `run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh` | `run_astribot_open_loop_8gpu_20260918.sh` |
| 真机四任务 Gae-WAM | `run_astribot_four_geoeffect_sequential_30k_8gpu_20260911.sh` | 同上；部署接口在 `scripts/deployment/` |

这些入口与**实际 run 的 resolved config**共同构成复现依据；旧脚本中的注释/默认实验名可能涉及早期方案，以 `experiment_registry.json` 指向的已评测 run 为准。`frozen_code/` 存在时优先用于相应历史实验；不存在时请在文档中注明该 run 缺少冻结源码，不把最新工作树宣称为原版逐字源码。

### 外部依赖与路径

保留 `pyproject.toml`、`uv.lock` 及第三方代码/许可证。源码包含兼容旧实验的模块，未因整理包而改写 trainer/evaluator。这里没有替你安装依赖；锁文件也不保证包含每台历史评测节点的驱动/Vulkan/cuRobo 修复。

需要自行准备：FLUX.2 基础模型、AE、Qwen、ActionDiT 初始化或待评测 final weights；合法获取的预处理数据；相应 teacher/Qwen cache；LIBERO/Plus、MuJoCo 和 RoboTwin/SAPIEN/cuRobo 的运行环境及场景/机器人资产。打包的第三方目录仅包含代码和轻量任务配置，不是完整仿真资产发行包。真机另需实际 SDK/ROS、设备控制器和安全核验。

路径说明：归档中的集群路径已统一脱敏为 `/data/user/…`、`/data/…` 等占位符，仅用于说明来源结构，**不代表解压后自动可用**。请将对应路径映射到本机，并使用新的 run 名称和空输出目录。保留各第三方 LICENSE，不替第三方代码重新授权。

## 4. Demo 与项目主页

- 论文：[paper.pdf](https://sunzr25.github.io/GaeWAM/downloads/paper.pdf)
- 演示视频：[`gae_wam_demo.mp4`](gae_wam_demo.mp4)
- 项目主页：[Gae-WAM project page](https://sunzr25.github.io/GaeWAM/)

## 5. 引用

```bibtex
@misc{sun2026gaewam,
  title  = {Gae-WAM: Aligning Visual and Action Predictions through Geometric Action Effects},
  author = {Sun, Zhirui and Wan, Qin and Bai, Xulong and Zhang, Chubin and Wang, Jianan and Tang, Yansong},
  year   = {2026},
  note   = {Project page: https://sunzr25.github.io/GaeWAM/}
}
```
