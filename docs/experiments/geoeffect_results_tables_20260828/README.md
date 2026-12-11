# GeoEffect 实验结果表（2026-08-28）

本目录把当前已完成且通过协议检查的四类实验整理为论文可复用的 LaTeX 表格：

- 标准 LIBERO：ImageWAM、DirectAlign、GeoEffect-2D、GeoEffect-2D+3D；
- LIBERO-Plus：ImageWAM 与 GeoEffect-2D+3D 的 10,030-task 完整配对评测；
- RoboTwin 续训：15 tasks × 100 episodes，在 clean / random 上的配对评测；
- RoboTwin 从头训练：step 5,000 中间 checkpoint 的 15 tasks × 100 clean 诊断。

## 文件

- `geoeffect_results_tables_snippets.tex`：可直接复制或 `\input{}` 到论文中的五张表；
- `geoeffect_results_tables_preview.tex`：独立编译入口；
- `geoeffect_results_tables_preview.pdf`：编译后的预览文档。

## 结果来源

1. 标准 LIBERO 四路对比：
   `/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1/evaluation/full40_t0_24_direct/fourway_comparison.md`
2. LIBERO-Plus：
   `/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/evaluation/libero_plus_full10030/comparison.md`
3. RoboTwin 续训 clean/random 100-episode：
   `/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/nomask_continuation_dual_clean_random_100ep_comparison.md`
4. RoboTwin 从头训练 step-5000：
   `/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_primary_from_init_scaleup15_15k/evaluation/robotwin-from-init-scaleup15-step5000-dual-clean-100ep-v1/imagewam_vs_geoeffect_step5000_clean_100ep.md`

## 解释边界

- RoboTwin 从头训练结果只是计划 15k steps 中的 step-5k 中途诊断，不能作为最终收敛结果；
- LIBERO-Plus 的 GeoEffect-2D 评测尚未完成，因此未把 partial result 写入表格；
- 当前表中的 GeoEffect 使用 `loss_weight=0.02`，0.01 / 0.05 参数实验尚无最终评测，不能把 0.02 称为“最优参数”；
- LIBERO-Plus 的 slice-level p-value 是未做多重比较校正的探索性统计，主要结论应以 overall paired result 为准。

## 编译

在本目录运行：

```bash
tectonic geoeffect_results_tables_preview.tex
```
