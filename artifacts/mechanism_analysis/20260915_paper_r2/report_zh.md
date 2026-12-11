# EffectWAM 机制分析：离线论文图第一批

本批完成组件分解、相机交互、任务异质性、evaluation-seed敏感性与teacher可用性背景图。它们定位效应，不构成视觉—动作因果机制已经得到证明。

## 新的直接交互检验

差值方向都是完整方法减控制方法；interaction=相机轴差值−其他六轴合并差值。两项使用相同原始task bootstrap抽样，保留协方差，不能由两个独立CI相减。

| 控制方法 | 相机 Δ pp | 其他六轴 Δ pp | Interaction pp | 95% CI | 三比较 Bonferroni 区间 |
|---|---:|---:|---:|---|---|
| Grounding-only | +4.253 | -0.059 | +4.312 | [+0.050, +8.340] | [-0.880, +9.254] |
| 2D-only | +5.378 | -0.213 | +5.592 | [+1.063, +10.066] | [+0.076, +10.983] |
| DirectAlign | +3.471 | -0.178 | +3.649 | [+0.319, +6.883] | [-0.473, +7.617] |

三项点估计都支持收益更集中于相机轴；三比较校正后，Grounding-only和DirectAlign区间跨零，2D-only的下界也接近零。不能把三项都写成强而稳定的机制证据。

## 任务贡献与限制

- 完整方法−Grounding-only / overall：正21、负17、平2；前5个正贡献任务占所有正贡献 57.2%。分母不是净提升，所有负向任务保留。
- 完整方法−Grounding-only / Camera Viewpoints：正19、负13、平8；前5个正贡献任务占所有正贡献 50.0%。分母不是净提升，所有负向任务保留。
- 完整方法−2D-only / overall：正21、负17、平2；前5个正贡献任务占所有正贡献 50.3%。分母不是净提升，所有负向任务保留。
- 完整方法−2D-only / Camera Viewpoints：正24、负9、平7；前5个正贡献任务占所有正贡献 50.2%。分母不是净提升，所有负向任务保留。
- 完整方法−DirectAlign / overall：正20、负18、平2；前5个正贡献任务占所有正贡献 55.6%。分母不是净提升，所有负向任务保留。
- 完整方法−DirectAlign / Camera Viewpoints：正18、负13、平9；前5个正贡献任务占所有正贡献 59.3%。分母不是净提升，所有负向任务保留。

- CI：suite分层、40个original task、20,000次bootstrap，bootstrap_seed=20260907。两eval seed共享同一task cluster。
- 主图使用pointwise 95% CI；interaction附98.333% percentile区间，作为三项Bonferroni调整的近似bootstrap区间。不声称精确同时覆盖。
- exact McNemar仅作为表格补充，不处理task内相关性；本次overall三比较Holm一族，七轴21比较另一族，与旧两比较报告的Holm family不同，旧报告未修改。
- 相机与其他轴比较仍有扰动难度/组成差异；不是固定物理状态的相机干预。没有因果归因，也没有独立training-seed方差估计。
- 历史日志身份和已存协议核对通过，但历史simulator二进制、完整源码与未记录重试不能完全追溯。沿用log-matched条件性解释。
- 所有图固定train seed42/final34720，eval42/43；不混seed44，不以新结果改权重。
- teacher背景图只用RoboTwin完整clean50任务；可用率不是精度，相关性不能证明teacher导致收益或退化。

## 尚未执行的机制实验

- 已锁定80状态，但可直接恢复的独立snapshot文件为0。详见view_probe/README.md。
- 960次action-chunk查询尚未执行；没有本轮明确GPU分配。没有新渲染、模型推理、回放或rollout。
- “共同变对 vs 共同接近”需要四消融在共同状态/有效teacher支持上的新诊断tensor；现有320-state只有两个方法，不能补猜其余方法。
- GT3D是sample-validated仿真复现标签，其与重建质心的语义差别必须先核实；本批不把边际成功率作精度机制证据。FullAlign需另外控制不同head/target/loss尺度，未混作严格单因素。

## 投稿使用建议

- 主文优先mechanism_viewpoint_main：作为扰动定位/组件分析图，而不是声称已经完成机制因果验证。
- supp_all_seven_axes、supp_per_task_heterogeneity、supp_evaluation_seed_sensitivity放补充材料。
- supp_teacher_availability_context仅作监督覆盖率背景，若版面不足可以只留表格。
- PDF是首选投稿格式，SVG可编辑，PNG为600dpi浏览/排版备份。英文图注见captions_en.md。
- 文件字体为DejaVu Sans，PDF嵌入TrueType，SVG保留文字；主图按双栏7.16英寸设计，最小字号7pt。
