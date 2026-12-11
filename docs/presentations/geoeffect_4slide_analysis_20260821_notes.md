# GeoEffect 四页分析 PPT — Speaker Notes

对应文件：`geoeffect_4slide_analysis_20260821.pptx`

## 第 1 页：Novelty——从“预测未来”到“绑定同一后果”

这页的核心不是声称 GeoEffect 比三篇工作更强，而是把研究问题的位置讲清楚。Bridge-WA 将一个先训练好的 5B future-change teacher 蒸馏成 future token、change map 和 motion-flow map，并在部署时保留 lightweight predictor 与 WorldBridge，让 action transformer 显式读取这些 priors。SelfWAM 更接近我们的“后果绑定”动机：训练时让 future visual query 读取 clean demonstration action，预测未来 RGB 与 robot self-mask；但 action query 被隔离，不读取 clean action 或 future token，作用主要通过共享模型训练间接发生。SG-WAM 则在 policy representation 内预测 action-conditioned dynamics tokens，用同一 policy 的 EMA 分支产生未来 target，并用 VGGT teacher 塑造几何感知 image tokens。

GeoEffect 的区别是：不预测一套可部署的 world prior，也不改 action forward；它从模型当前预测的 endpoint edit 与 action chunk 各自读出后果，并把两者对齐到同一个解析的 task-centric g*。g* 是相对 2D moments 加 sparse world-frame delta xyz。这个接口直接监督最终两条输出，但在推理时完全删除。

不能声称：GeoEffect 不是 4D world model，不做完整动力学或多模态 rollout；当前实验也不能证明 3D 必要或 random/OOD 更鲁棒。

引用：

- Bai et al., “Bridge-WA: Predicting Where and How the World Changes for Robotic Action”, 2026. https://arxiv.org/abs/2607.02195
- Pan et al., “SelfWAM: A Self-Grounded Unified World Action Model for Fast Robot Control”, 2026. https://arxiv.org/abs/2608.00725
- Zhao et al., “SG-WAM: Self-Guided World Modeling in Geometry-Aware Policy Space”, 2026. https://arxiv.org/abs/2608.01397

消歧：本页 SG-WAM 是 arXiv:2608.01397，不是 arXiv:2608.08839 的 Text-Grounded and Spatial-aware Semantic Guidance for World-Action Models。

## 第 2 页：最新实验结果

严格 frozen-seed paired clean 结果中，ImageWAM 是 87.0%，GeoEffect package 是 92.0%，净提升 5 pp。逐条配对翻转是 24 比 9；exact McNemar p=0.0135，但 task-stratified bootstrap 95% CI 约为 [-0.33, +12] pp，跨任务不确定性仍需更多任务/seed。

收益主要集中在 open_microwave、place_can_basket、handover_block 和 stack_bowls_three。Random 条件下两者都是 89.33%，翻转 9 比 9；place_can_basket 正向，但 open_microwave 和 stack_bowls_three 退化，因此不能支持鲁棒性提升。

当前是 GeoEffect package（Mask + 2D + 3D）对纯 ImageWAM。Mask-ImageWAM 与 2D-only attribution 未完成，+5 pp 不能归因给 3D。

本地证据：

- `/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/imagewam_vs_geoeffect_clean_random_detailed.json`
- `evaluate_results/robotwin/.../closed_loop_{imagewam,geoeffect_imagewam}_{clean,random}_epoch5_v1/summary.json`

## 第 3 页：GeoEffect 带来了什么、损害了什么

GeoEffect 是有方向的归纳偏置。它从当前预测的 endpoint edit 与 action chunk 分别读取 effect，再对齐到同一个 g*；梯度会回到 edit/action 主干。末期 shuffled-action gap 为 +0.0446，说明 Action Effect Head 未完全忽略 action。Clean 的配对翻转说明它能救回边界失败；共同成功的 252 条 clean 轨迹完成步数近乎不变，表明主要改变成败边界，不是普遍提速。

局限是 12D g* 过粗：没有 rotation、contact、articulation、phase 和 object roles；单一 demonstration endpoint 可能压制多种合理未来；遮挡/多物体时 visual-hull teacher 更噪。虽然 lambda_effect=0.02，末期 weighted effect loss 约 0.0037，高于 action loss 约 0.0021，因此不能把它视为无影响的微弱正则。

当前结论：clean consequence binding 有正向信号；random robustness、3D necessity 和完整动力学均未被证明。

本地证据：`docs/geoeffect_imagewam.md`、`train_geoeffect_imagewam.log`、paired detailed JSON。

## 第 4 页：后续工作

按 claim 逐级解锁：

1. 完成 ImageWAM / Mask-ImageWAM / GeoEffect-3D 的 matched clean+random，隔离 mask 与 effect。
2. 跑 architecture-matched GeoEffect-2D，隔离 world-frame 3D 增量。
3. 如果 effect binding 成立，升级 role/phase-aware relational effect：manipuland–goal/partner 分槽，加入 rotation、articulation、contact-state；不要盲目增加 loss 权重。
4. 做 clean→random、view drop、K/T corruption、teacher confidence 与 matched intervention。
5. 只有 15-task primary 为正，再扩 RoboTwin-50 和多个 optimization seeds。

本地来源：`docs/geoeffect_imagewam.md` §14–§17。
