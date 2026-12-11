# Grounding-only evaluation seed42 完整结果

固定方向：M=完整2D+3D，C=Grounding-only；正差值表示完整方法更高。
两方法 training seed42，各自固定最终 step034720；这里只分析 evaluation seed42，不混入seed43/44。
日志初态、指令、配置身份和推理协议匹配；历史模拟器二进制、完整评测源码与未记录重试处理未完全核实。
**以下是 descriptive/log-matched comparison；CI/p以共同历史协议成立为前提，不能无条件称严格配对实验。**

统计：suite分层、(suite, original_task_id)原始任务聚类bootstrap，20,000次，bootstrap_seed=20260907；
pooled/micro差值、逐项percentile95% CI。McNemar为rollout级双侧exact检验，不处理任务内相关性。
本次单seed七轴按7项一族Holm校正，属于事后探索；overall和分suite/难度报告raw p，CI不是同时置信区间。

## 主要解读

- Plus整体：完整方法净多88个成功，+0.877pp；原始任务cluster CI为[-0.878,+2.853]pp，跨0。rollout级exact p=0.01143不能替代任务相关性处理，因此不能据该p值声称总体跨任务优势稳定。
- 相机视角：净多77个成功，+4.816pp，cluster CI=[+1.576,+7.882]pp；七轴Holm p=1.518e-5。该项是当前最明确的、针对视角扰动的正向结果，不代表所有轴改善。
- Plus Object套件：完整方法净少60个成功，-2.383pp，cluster CI=[-4.196,-0.737]pp，必须保留这一负向结果；套件检验为未作多重校正的探索性分解。
- Plus原始40任务中16个净正、18个净负、6个持平；最大的两个正向任务分别+60和+58，说明整体净差受任务间异质性影响。相机轴自身为21个净正、9个净负、10个持平。
- Standard整体仅+0.2pp，cluster CI=[-0.8,+1.2]pp，raw p=0.860；目前看不到明确差异。

## standard / overall

| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---|---:|---:|
| overall | 1000 | 980 (98.00%) | 982 (98.20%) | +0.200 | [-0.800, +1.200] | 0.86005 | — |

## standard / suite

| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---|---:|---:|
| Spatial | 250 | 239 (95.60%) | 244 (97.60%) | +2.000 | [+0.000, +4.000] | 0.266846 | — |
| Object | 250 | 250 (100.00%) | 250 (100.00%) | +0.000 | [+0.000, +0.000] | 1 | — |
| Goal | 250 | 248 (99.20%) | 246 (98.40%) | -0.800 | [-3.600, +1.600] | 0.6875 | — |
| Long / LIBERO-10 | 250 | 243 (97.20%) | 242 (96.80%) | -0.400 | [-2.400, +2.000] | 1 | — |

## plus / overall

| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---|---:|---:|
| overall | 10030 | 8064 (80.40%) | 8152 (81.28%) | +0.877 | [-0.878, +2.853] | 0.0114275 | — |

## plus / axis

| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---|---:|---:|
| 背景纹理 | 1076 | 908 (84.39%) | 931 (86.52%) | +2.138 | [-2.670, +7.000] | 0.0979297 | 0.489649 |
| 相机视角 | 1599 | 1215 (75.98%) | 1292 (80.80%) | +4.816 | [+1.576, +7.882] | 2.16867e-06 | 1.51807e-05 |
| 语言指令 | 1537 | 1350 (87.83%) | 1348 (87.70%) | -0.130 | [-4.703, +5.225] | 0.935809 | 1 |
| 光照条件 | 1142 | 1098 (96.15%) | 1099 (96.23%) | +0.088 | [-3.524, +4.032] | 1 | 1 |
| 物体布局 | 1525 | 1222 (80.13%) | 1199 (78.62%) | -1.508 | [-5.128, +2.395] | 0.0807086 | 0.484252 |
| 机器人初态 | 1550 | 749 (48.32%) | 756 (48.77%) | +0.452 | [-1.573, +2.449] | 0.701561 | 1 |
| 传感器噪声 | 1601 | 1522 (95.07%) | 1527 (95.38%) | +0.312 | [-2.112, +2.980] | 0.706882 | 1 |

## plus / suite

| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---|---:|---:|
| Spatial | 2402 | 2033 (84.64%) | 2102 (87.51%) | +2.873 | [-0.718, +7.965] | 0.000193582 | — |
| Object | 2518 | 2161 (85.82%) | 2101 (83.44%) | -2.383 | [-4.196, -0.737] | 6.32306e-06 | — |
| Goal | 2591 | 1912 (73.79%) | 1982 (76.50%) | +2.702 | [-1.536, +7.681] | 0.000113772 | — |
| Long / LIBERO-10 | 2519 | 1958 (77.73%) | 1967 (78.09%) | +0.357 | [-2.331, +2.820] | 0.670316 | — |

## plus / difficulty

| 分项 | N | Grounding-only | 2D+3D | 差值pp | task-cluster 95% CI | raw p | Holm p |
|---|---:|---:|---:|---:|---|---:|---:|
| 1 | 1644 | 1521 (92.52%) | 1504 (91.48%) | -1.034 | [-3.512, +1.217] | 0.17763 | — |
| 2 | 2202 | 2003 (90.96%) | 2012 (91.37%) | +0.409 | [-1.586, +2.573] | 0.585447 | — |
| 3 | 2094 | 1754 (83.76%) | 1787 (85.34%) | +1.576 | [+0.092, +3.131] | 0.0382383 | — |
| 4 | 1886 | 1457 (77.25%) | 1469 (77.89%) | +0.636 | [-2.010, +3.721] | 0.475908 | — |
| 5 | 2083 | 1214 (58.28%) | 1263 (60.63%) | +2.352 | [-0.702, +5.307] | 0.00924045 | — |
| unlabelled | 121 | 115 (95.04%) | 117 (96.69%) | +1.653 | [-11.429, +12.500] | 0.753906 | — |

## 日志逐条对照四格表

| Benchmark | 两者成功 n11 | 仅完整方法成功 n10 | 仅Grounding-only成功 n01 | 两者失败 n00 |
|---|---:|---:|---:|---:|
| standard | 965 | 17 | 15 | 3 |
| plus | 7516 | 636 | 548 | 1330 |

## 原始任务贡献

- standard: 正向9，负向7，持平24；未删除任何任务。
  - 最大正向：libero_10/3 KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it: +2; libero_spatial/4 pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate: +2; libero_10/2 KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it: +1; libero_goal/1 put_the_bowl_on_the_stove: +1; libero_goal/9 put_the_wine_bottle_on_the_rack: +1
  - 最大负向：libero_goal/2 put_the_wine_bottle_on_top_of_the_cabinet: -3; libero_10/4 LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate: -1; libero_10/6 LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate: -1; libero_10/8 KITCHEN_SCENE8_put_both_moka_pots_on_the_stove: -1; libero_10/9 KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it: -1
- plus: 正向16，负向18，持平6；未删除任何任务。
  - 最大正向：libero_goal/3 open_the_top_drawer_and_put_the_bowl_inside: +60; libero_spatial/4 pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate: +58; libero_goal/6 put_the_cream_cheese_in_the_bowl: +23; libero_10/2 KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it: +15; libero_goal/5 push_the_plate_to_the_front_of_the_stove: +14
  - 最大负向：libero_10/4 LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate: -19; libero_object/6 pick_up_the_butter_and_place_it_in_the_basket: -19; libero_object/8 pick_up_the_chocolate_pudding_and_place_it_in_the_basket: -17; libero_goal/9 put_the_wine_bottle_on_the_rack: -16; libero_object/3 pick_up_the_bbq_sauce_and_place_it_in_the_basket: -16

## 解释限制

- Plus主指标是全部10,030个rollout的micro成功率；终端四suite等权平均不是该主指标。
- 单个training seed、固定checkpoint，不能估计独立训练seed方差；本报告不分析其它evaluation seeds。
- 各轴和难度分解属于post-hoc探索；相机视角优势不能外推为所有扰动轴普遍改善。
- rollout耗时受硬件/调度/失败轨迹长度影响，不当作同条件策略推理速度；此报告未作延迟优劣结论。
- 本轮仅CPU分析既有日志，不新增rollout、不更改训练或评测队列。

## 英文论文表述草稿

At fixed final checkpoints (training seed 42), evaluation seed 42 yields 81.28% for the full 2D+3D model versus 80.40% for Grounding-only on LIBERO-Plus (+0.88 percentage points). This is a descriptive advantage: the suite-stratified original-task bootstrap interval spans zero (95% CI, -0.88 to +2.85 pp), despite a rollout-level exact McNemar p-value of 0.0114. The post-hoc camera-viewpoint contrast is more pronounced (+4.82 pp; task-cluster CI, +1.58 to +7.88 pp; seven-axis Holm-adjusted p=1.52e-5), whereas the Object suite favors Grounding-only (-2.38 pp for the full model). Thus the strongest observed benefit is targeted viewpoint robustness, not a universal improvement. This report contains one evaluation seed and no independent training-seed variance estimate. Tests use matched logged rollout identities and are conditional on a shared historical protocol, whose simulator/evaluator provenance is not fully verified.

复现：`CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/report_grounding_only_seed42_20260910.py --output <新目录>`。
