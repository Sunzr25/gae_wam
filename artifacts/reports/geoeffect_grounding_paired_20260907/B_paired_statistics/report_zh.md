# 完整2D+3D对DirectAlign及2D-only：已有日志直接对比

**严格历史协议验收未完成。**日志身份配对通过；历史模拟器版本和termination实现未完整存档。因此以下主要解释为描述性差异，CI及p仅为日志配对且共同历史协议成立条件下的探索性分析，不能无条件宣称严格配对显著性。

## 核心结论

固定各方法training-seed42、最终step34720 checkpoint，重复evaluation seeds42/43。
Plus overall对DirectAlign +0.404pp，任务CI[-0.385,1.200]；对2D-only +0.678pp，任务CI[-0.500,1.925]。两项在两个eval seed均正，但task-cluster层面总体优势尚不确定。
对2D-only的rollout exact p=0.00529、overall Holm p=0.01057，与跨零task CI不同，不能挑有利的p替代cluster解释。
Standard合并仅+0.20/+0.25pp，CI均跨零，且分seed方向不一致。
相机轴合并对DirectAlign +3.471pp，CI[0.402,6.529]；对2D-only +5.378pp，CI[1.275,9.389]。日志层的targeted camera优势清楚，但这不是所有扰动普遍提高，也不消除历史协议证据限制。

## 每seed与合并总体（N见CSV，Standard1000/2000，Plus10030/20060）

| Benchmark / 对照 / seeds / 项目 | Δ pp | 原始任务95% CI | n11 / n10 / n01 / n00 | exact p | Holm p |
|---|---:|---|---|---:|---:|
| LIBERO / 2D+3D - DirectAlign / 42 / overall | +1.000 | [0.000, 2.100] | 959 / 23 / 13 / 5 | 0.1325 | — |
| LIBERO / 2D+3D - DirectAlign / 43 / overall | -0.600 | [-1.800, 0.700] | 959 / 17 / 23 / 1 | 0.42959 | — |
| LIBERO / 2D+3D - DirectAlign / 42+43 / overall | +0.200 | [-0.700, 1.100] | 1918 / 40 / 36 / 6 | 0.73101 | — |
| LIBERO / 2D+3D - 2D-only / 42 / overall | -0.100 | [-1.000, 0.700] | 968 / 14 / 15 / 3 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 43 / overall | +0.600 | [-0.600, 1.900] | 948 / 28 / 22 / 2 | 0.47989 | — |
| LIBERO / 2D+3D - 2D-only / 42+43 / overall | +0.250 | [-0.400, 0.950] | 1916 / 42 / 37 / 5 | 0.65296 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / overall | +0.518 | [-0.647, 1.742] | 7610 / 542 / 490 / 1388 | 0.11234 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / overall | +0.289 | [-0.668, 1.236] | 7618 / 538 / 509 / 1365 | 0.38686 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / overall | +0.404 | [-0.385, 1.200] | 15228 / 1080 / 999 / 2753 | 0.079313 | 0.07931336316351172 |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / overall | +0.867 | [-0.747, 2.805] | 7513 / 639 / 552 / 1326 | 0.012671 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / overall | +0.489 | [-0.682, 1.701] | 7555 / 601 / 552 / 1322 | 0.15745 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / overall | +0.678 | [-0.500, 1.925] | 15068 / 1240 / 1104 / 2648 | 0.0052859 | 0.010571871611347473 |

## 官方七轴：全部保留，包括负向项

| Benchmark / 对照 / seeds / 项目 | Δ pp | 原始任务95% CI | n11 / n10 / n01 / n00 | exact p | Holm p |
|---|---:|---|---|---:|---:|
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Background Textures | +0.743 | [-2.463, 4.074] | 860 / 71 / 63 / 82 | 0.54553 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Camera Viewpoints | +3.565 | [0.131, 7.013] | 1141 / 151 / 94 / 213 | 0.00032772 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Language Instructions | -1.236 | [-3.740, 1.164] | 1306 / 42 / 61 / 128 | 0.075619 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Light Conditions | -0.876 | [-3.195, 1.322] | 1079 / 20 / 30 / 13 | 0.20264 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Objects Layout | +1.115 | [-1.842, 4.480] | 1112 / 87 / 70 / 256 | 0.20147 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Robot Initial States | +0.129 | [-2.342, 2.646] | 635 / 121 / 119 / 675 | 0.94855 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42 / Sensor Noise | -0.187 | [-2.163, 1.754] | 1477 / 50 / 53 / 21 | 0.8439 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Background Textures | +1.859 | [-1.438, 5.123] | 824 / 86 / 66 / 100 | 0.12301 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Camera Viewpoints | +3.377 | [-0.549, 7.005] | 1114 / 150 / 96 / 239 | 0.00069565 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Language Instructions | -1.561 | [-3.907, 0.581] | 1314 / 44 / 68 / 111 | 0.029302 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Light Conditions | +0.000 | [-1.407, 1.258] | 1073 / 25 / 25 / 19 | 1 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Objects Layout | -1.508 | [-3.720, 0.573] | 1187 / 53 / 76 / 209 | 0.052324 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Robot Initial States | +0.323 | [-1.944, 2.493] | 638 / 127 / 122 / 663 | 0.79995 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 43 / Sensor Noise | -0.187 | [-2.430, 1.888] | 1468 / 53 / 56 / 24 | 0.84819 | — |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Background Textures | +1.301 | [-1.325, 3.925] | 1684 / 157 / 129 / 182 | 0.11021 | 0.8816540371134551 |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Camera Viewpoints | +3.471 | [0.402, 6.529] | 2255 / 301 / 190 / 452 | 6.2115e-07 | 8.074981713186303e-06 |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Language Instructions | -1.399 | [-3.705, 0.693] | 2620 / 86 / 129 / 239 | 0.0040726 | 0.04479841083189852 |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Light Conditions | -0.438 | [-2.022, 1.082] | 2152 / 45 / 55 / 32 | 0.3682 | 1.0 |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Objects Layout | -0.197 | [-2.136, 1.803] | 2299 / 140 / 146 / 465 | 0.76755 | 1.0 |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Robot Initial States | +0.226 | [-1.946, 2.406] | 1273 / 248 / 241 / 1338 | 0.78617 | 1.0 |
| LIBERO-Plus / 2D+3D - DirectAlign / 42+43 / Sensor Noise | -0.187 | [-1.913, 1.550] | 2945 / 103 / 109 / 45 | 0.73139 | 1.0 |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Background Textures | -1.022 | [-6.186, 4.205] | 855 / 76 / 87 / 58 | 0.43357 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Camera Viewpoints | +5.253 | [0.750, 9.688] | 1111 / 181 / 97 / 210 | 5.3118e-07 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Language Instructions | -1.431 | [-5.072, 2.326] | 1284 / 64 / 86 / 103 | 0.086071 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Light Conditions | +2.627 | [-3.048, 9.976] | 1032 / 67 / 37 / 6 | 0.0042325 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Objects Layout | -0.066 | [-3.482, 3.630] | 1114 / 85 / 86 / 240 | 1 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Robot Initial States | +0.710 | [-1.457, 3.075] | 634 / 122 / 111 / 683 | 0.51248 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42 / Sensor Noise | -0.250 | [-1.889, 1.448] | 1483 / 44 / 48 / 26 | 0.75465 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Background Textures | -3.717 | [-8.392, 0.333] | 849 / 61 / 101 / 65 | 0.0020865 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Camera Viewpoints | +5.503 | [1.118, 9.774] | 1077 / 187 / 99 / 236 | 2.1726e-07 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Language Instructions | -2.472 | [-6.014, 1.321] | 1304 / 54 / 92 / 87 | 0.0020901 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Light Conditions | +0.000 | [-2.174, 2.877] | 1069 / 29 / 29 / 15 | 1 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Objects Layout | +0.984 | [-1.155, 3.236] | 1156 / 84 / 69 / 216 | 0.25763 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Robot Initial States | +1.419 | [-0.824, 3.774] | 633 / 132 / 110 / 675 | 0.17692 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 43 / Sensor Noise | +0.125 | [-1.827, 1.871] | 1467 / 54 / 52 / 28 | 0.92269 | — |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Background Textures | -2.370 | [-6.837, 1.895] | 1704 / 137 / 188 / 123 | 0.0054644 | 0.05464413409072669 |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Camera Viewpoints | +5.378 | [1.275, 9.389] | 2188 / 368 / 196 / 446 | 3.976e-13 | 5.566453997899042e-12 |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Language Instructions | -1.952 | [-5.471, 1.726] | 2588 / 118 / 178 / 190 | 0.00058205 | 0.0069845729629527935 |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Light Conditions | +1.313 | [-2.227, 5.659] | 2101 / 96 / 66 / 21 | 0.022406 | 0.20165122533234817 |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Objects Layout | +0.459 | [-1.672, 2.684] | 2270 / 169 / 155 / 456 | 0.47021 | 1.0 |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Robot Initial States | +1.065 | [-0.741, 3.073] | 1267 / 254 / 221 / 1358 | 0.14195 | 0.9936684795373139 |
| LIBERO-Plus / 2D+3D - 2D-only / 42+43 / Sensor Noise | -0.062 | [-1.434, 1.337] | 2950 / 98 / 100 / 54 | 0.94337 | 1.0 |

## Standard各suite

| Benchmark / 对照 / seeds / 项目 | Δ pp | 原始任务95% CI | n11 / n10 / n01 / n00 | exact p | Holm p |
|---|---:|---|---|---:|---:|
| LIBERO / 2D+3D - DirectAlign / 42 / libero_10 | +1.200 | [-1.600, 3.600] | 231 / 11 / 8 / 0 | 0.64761 | — |
| LIBERO / 2D+3D - DirectAlign / 42 / libero_goal | +2.000 | [0.000, 4.400] | 239 / 7 / 2 / 2 | 0.17969 | — |
| LIBERO / 2D+3D - DirectAlign / 42 / libero_object | +0.400 | [0.000, 1.200] | 249 / 1 / 0 / 0 | 1 | — |
| LIBERO / 2D+3D - DirectAlign / 42 / libero_spatial | +0.400 | [-1.600, 2.400] | 240 / 4 / 3 / 3 | 1 | — |
| LIBERO / 2D+3D - DirectAlign / 43 / libero_10 | -0.800 | [-4.800, 4.000] | 227 / 10 / 12 / 1 | 0.83181 | — |
| LIBERO / 2D+3D - DirectAlign / 43 / libero_goal | -0.800 | [-2.800, 0.800] | 238 / 5 / 7 / 0 | 0.77441 | — |
| LIBERO / 2D+3D - DirectAlign / 43 / libero_object | -0.400 | [-1.200, 0.000] | 249 / 0 / 1 / 0 | 1 | — |
| LIBERO / 2D+3D - DirectAlign / 43 / libero_spatial | -0.400 | [-1.200, 0.000] | 245 / 2 / 3 / 0 | 1 | — |
| LIBERO / 2D+3D - DirectAlign / 42+43 / libero_10 | +0.200 | [-3.000, 3.400] | 458 / 21 / 20 / 1 | 1 | — |
| LIBERO / 2D+3D - DirectAlign / 42+43 / libero_goal | +0.600 | [-0.600, 1.800] | 477 / 12 / 9 / 2 | 0.66362 | — |
| LIBERO / 2D+3D - DirectAlign / 42+43 / libero_object | +0.000 | [-0.600, 0.600] | 498 / 1 / 1 / 0 | 1 | — |
| LIBERO / 2D+3D - DirectAlign / 42+43 / libero_spatial | +0.000 | [-1.000, 1.200] | 485 / 6 / 6 / 3 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 42 / libero_10 | -0.800 | [-3.200, 1.200] | 237 / 5 / 7 / 1 | 0.77441 | — |
| LIBERO / 2D+3D - 2D-only / 42 / libero_goal | -0.400 | [-2.400, 1.600] | 243 / 3 / 4 / 0 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 42 / libero_object | +0.400 | [0.000, 1.200] | 249 / 1 / 0 / 0 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 42 / libero_spatial | +0.400 | [-0.800, 1.600] | 239 / 5 / 4 / 2 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 43 / libero_10 | +0.400 | [-2.400, 3.600] | 224 / 13 / 12 / 1 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 43 / libero_goal | +0.000 | [-2.400, 2.400] | 237 / 6 / 6 / 1 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 43 / libero_object | -0.400 | [-1.200, 0.000] | 249 / 0 / 1 / 0 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 43 / libero_spatial | +2.400 | [0.000, 6.000] | 238 / 9 / 3 / 0 | 0.146 | — |
| LIBERO / 2D+3D - 2D-only / 42+43 / libero_10 | -0.200 | [-1.400, 1.400] | 461 / 18 / 19 / 2 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 42+43 / libero_goal | -0.200 | [-1.400, 1.000] | 480 / 9 / 10 / 1 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 42+43 / libero_object | +0.000 | [0.000, 0.000] | 498 / 1 / 1 / 0 | 1 | — |
| LIBERO / 2D+3D - 2D-only / 42+43 / libero_spatial | +1.400 | [-0.200, 3.600] | 477 / 14 / 7 / 2 | 0.18925 | — |

## 原始任务贡献集中度（不剔除任何任务）

- 对DirectAlign：40个任务中正向20、负向18、零2。前5个正向任务净贡献合计144，总体净差81；正负抵消，不将其表述为占比。
  libero_spatial/3: +34; libero_10/7: +30; libero_spatial/2: +29; libero_spatial/4: +26; libero_10/5: +25
- 对2D-only：40个任务中正向21、负向17、零2。前5个正向任务净贡献合计200，总体净差136；正负抵消，不将其表述为占比。
  libero_spatial/4: +78; libero_spatial/3: +34; libero_spatial/8: +34; libero_10/5: +30; libero_10/2: +24


## 局限与复现

同一training seed，不提供独立训练seed方差估计。per-task CSV覆盖每seed/合并和扰动分解；未因负向task而筛选。Task A尚未运行，不能据这些结果调整其权重或给Grounding-only写结论。
脚本 `scripts/analysis/geoeffect_grounding_paired_20260907.py`，CPU运行，--output需指定新目录避免覆盖。统计tests见 `tests/test_geoeffect_grounding_paired_20260907.py`（5 tests覆盖交换符号/p不变、相同列/无discordance、duplicate、missing、分项加和及跨seed40簇）。
