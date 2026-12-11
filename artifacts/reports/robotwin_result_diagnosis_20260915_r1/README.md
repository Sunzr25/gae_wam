# RoboTwin 当前结果诊断

快照：2026-09-15 02:57:14 UTC / 北京时间10:57:14。独立离线分析；未修改实验，未启动训练或评测。

## 结论

当前更准确的描述是：**Clean 有小幅描述性优势，但已完成任务上的 Random 泛化更差，而且已不只是静态任务拖累。**
不能由此证明过拟合、teacher 错误或 agreement 是原因。一个 training seed、固定最终 checkpoint、不同实际评测实例，不支持独立训练方差或严格配对显著性结论。
此前基于较少任务的偏乐观外推应更新，不能继续假设动态任务会普遍追回。

## 已观测成绩

| 范围 | ImageWAM | EffectWAM | E−I |
|---|---:|---:|---:|
| 全50任务 Clean，各5000条 | 4122/5000，82.44% | 4199/5000，83.98% | +1.54 pp |
| 共同完成30任务 Clean，各3000条 | 2473/3000，82.43% | 2546/3000，84.87% | +2.43 pp |
| 同样30任务 Random，各3000条 | 455/3000，15.17% | 391/3000，13.03% | −2.13 pp |

ImageWAM Random全量916/5000=18.32%，Clean/Random等权平均50.38%。
EffectWAM Random记录428/3345=12.80%，30完成/8进行中/12未开始；这不是与ImageWAM最终18.32%直接可比的结果。
同30任务的Clean→Random下降分别为67.27/71.83 pp，EffectWAM多下降4.57 pp（不同rollout集合的描述性差分，不是因果估计）。
全50 Clean为23胜/11平/16负；共同30 Random为9胜/3平/18负。这里胜负指逐任务成功数大小，不是显著性。

## 差距集中在哪

| Random分组 | 任务数 | ImageWAM成功 | EffectWAM成功 | 净差 | 分组pp差 |
|---|---:|---:|---:|---:|---:|
| 可移动目标 | 27 | 344/2700 | 323/2700 | −21 | −0.78 |
| 固定物体接触 | 2 | 99/200 | 61/200 | −38 | −19.00 |
| 固定底座关节物体 | 1 | 12/100 | 7/100 | −5 | −5.00 |

分组沿用之前依据冻结任务物理属性的划分，不按结果重新分类。开合任务不是简单静态任务。
固定接触的两项是click_alarmclock 56→31、click_bell 43→30；占净落后64次的38次，但不能据此忽视其他28任务净落后26次。
可移动目标27任务中9胜/3平/15负；正向任务净贡献+33，负向任务−54。

较大的负向项：dump_bin_bigbin 80→70、place_bread_skillet 15→8、place_cans_plasticbox 12→5、place_empty_cup 8→3、place_burger_fries 9→4。
较清楚的正向项：beat_block_hammer 5→13、pick_diverse_bottles 29→36、pick_dual_bottles 43→49。小样本单任务差不自动显著。

相对9月14日19项完成的旧快照，新增完成11项的净差为−32；动态任务从16项净+11更新为27项净−21。
原先看好的place_fan实际1→0、place_mouse_pad实际0→1，尚无明显救分。任务名称或“动态”分类不能可靠预测哪一方获胜。

同30任务中，16项Clean有增益，但Random只5项仍正向、2项持平、9项负向。
例：handover_block Clean34→58 / Random3→2；blocks_ranking_size 69→82 / 1→1；move_stapler_pad 29→40 / 0→0；place_dual_shoes72→81 / 12→10。

## 原因：证据与假说

1. **共同分布变化是事实。** 两边均用2500 clean（2475训练/25验证），不是clean+random训练。冻结random配置开启随机背景、杂物、光照、桌高变化；random_head_camera_dis=0。桌高采样实际在[-0.03,0]米。不能把这轮Random等同LIBERO-Plus相机视角轴。
   当前unified-v3/30FPS、无non-idle，与ImageWAM发布主表数据协议不同；两边共享这些设置，不能单独解释E−I差，但也不能把这里的绝对低分等同完整官方配方表现。
2. **辅助监督与成功判据的匹配不足是合理假说，不是已证因果。** 实际teacher是各视图质心/面积变化和重建3D质心位移，orientation=false；目标mask不包含机器人、夹爪和接收容器。它不直接监督目标-夹爪接触、关节角、容器内外或多对象排序关系，公共模型仍然可以从RGB/action监督中学习这些信息。
   click_alarmclock/click_bell在代码中是固定物体，成功判据是夹爪接触位置落在目标接触点附近（XY约2.5–3cm、Z约3cm）。目标3D位移不能区分成功点击与未接触；腕部2D变化仍可能非零。这个目标的区分力可能不足，但不是直接把动作约束成零，也不能由结果证明负迁移机制。
3. **不能简单归因“teacher覆盖低”。** 既有4096窗口均衡审计，2D可用3741/4096=91.33%，3D可用3085/4096=75.32%，每任务均有样本。它是原生sidecar、增强和噪声加权前的可用率，不是位移准确率或实际训练有效率。空杯仅6/82=7.32%，有明确质量豁免，但不能用一项解释全部负向结果。click_alarmclock/click_bell的3D可用率为79.27%/67.07%，也并非完全没监督。
4. **过拟合尚未证实。** 两个最终trainer state都为30k、global384、micro12×accum4×8、epoch21、545062训练窗口；约21轮数据暴露。eval_every=0，没有随训练步数变化的独立泛化曲线，只有最终rollout和训练损失，无法区分训练过久、目标偏置或其他原因。加上当前只有一个training seed，不应断言是agreement或3D造成。
5. **未发现足以替代模型表现解释的评测配置差异。** 已有manifest记录1607源文件一致、normalized deployment diff为空、归一化一致；公共action-only推理无teacher/mask，都是最终step30k、Qwen128、BF16、10步去噪、horizon/replan16。当前已完成记录里的失败均达到原任务step limit，没有把异常中断填成失败的证据。

旧9月11日准备文档曾写ImageWAM为micro48×accum1；本次核对这两个实际最终run的config和trainer_state均为12×4，该旧说明不适用于当前最终run，不能拿它解释性能差异。以`analysis.json.training_states`中的实际来源为准。

## 最终平均分能否赢

固定Clean领先77次，ImageWAM最终Random916次：

- EffectWAM Random839/5000=16.78%时，两套平均恰好50.38%。
- EffectWAM Random至少840次（16.80%）才严格超过两套平均。
- 要单独赢Random，至少917次（18.34%）。

已完成30任务EffectWAM391次；尚未完成20任务ImageWAM已知461次。
所以这20任务EffectWAM至少449次（22.45%）才能赢两套平均，相对ImageWAM最多净少12次；净少13次就打平。
若要Random本身翻盘，这20任务必须至少526次，净多65次（+3.25 pp）。

| 尚未完成20任务最终净差假设 | EffectWAM最终Random | 两套平均 | 平均E−I |
|---|---:|---:|---:|
| +20次 | 17.44% | 50.71% | +0.33 pp |
| 0次 | 17.04% | 50.51% | +0.13 pp |
| −13次 | 16.78% | 50.38% | 0 |
| −25次 | 16.54% | 50.26% | −0.12 pp |
| −40次 | 16.24% | 50.11% | −0.27 pp |

仅沿各物理组的已完成任务均值外推，最终Random差约−2.12pp、两套平均差约−0.29pp。这是粗糙情景，不是点预测、置信区间或胜率；未完成任务非随机样本。
后面有ImageWAM已达85%/86%的两项摇瓶任务，若我们也做得不错，总Random比例会自然上升，但对双方差值不一定有帮助。这两项即使都100%，也只净追回29次。

## 统计/来源限制与建议

- 同evaluation seed不等于同实例：Clean同task+scene seed共有4692/5000，但同seed且相同指令只有170对；当前Random30任务分别2845/3000和109对。仅seed+指令相同仍不足以证明随机过程和起始图像严格匹配。本报告不做McNemar或配对显著性推断。
- 没有独立training-seed方差；逐任务100条，1–3次差不宜解释为稳定优势。
- 分组及情景是看过结果后的探索性分析；不删除静态或负向任务，不改变主指标。
- 合理行动是保持固定checkpoint/协议完成余下评测，保留Clean和Random分开报告。若需要进一步定位，可优先看现有click_alarmclock、dump_bin_bigbin、place_cans_plasticbox等视频，区分目标识别、未抓起、掉落、放置失败；本轮未以任务名或最终姿态猜测具体失败阶段。
- 不应据此立即调低loss、换teacher、挑早期checkpoint或开启重训。因果归因需要另行批准的控制实验，不能通过本轮事后结果选择方法设置。

## 产物与复现

`source_snapshot.json`记录原始路径、run身份和固定计数；`analysis.json`记录分组、精确阈值、配置差、trainer state、teacher和配对限制；`per_task.csv`包含全部50任务的Clean/Random及teacher可用率。

```bash
cd /data/user/mask3dimagewam/maskimagewam
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/robotwin_result_diagnosis_20260915.py --output artifacts/reports/robotwin_result_diagnosis_new_snapshot
```

输出目录非空/已存在时拒绝覆盖；运行会捕获新的实时快照，故未完成部分可能增长。固定旧快照的数值直接见已保存JSON。
验证：两套Clean及ImageWAM Random通过既有逐rollout完整性检查；Random共同完成任务、分组、逐任务和总体计数一致；未完成task的净差留空；平均分839/840阈值已做整数回归核对。
