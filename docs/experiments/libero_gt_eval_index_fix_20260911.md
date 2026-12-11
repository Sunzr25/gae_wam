# GT r2：补齐第一次训练内验证的实际样本索引

## 原因与修复范围

GT r1已完成100个训练step（最后loss=0.5931），但在第一次训练内验证时失败。训练DataLoader会保留并batch `gt_displacement_sample_index`；验证直接读取dataset样本后，经 `Wan22Trainer._to_batched_eval_sample` 重建字典时丢失了该字段，导致GT loss读取索引时报KeyError。

r2只在该验证batch函数中保留实际返回的样本索引，将标量转为`[B]`，并校验batch维度。没有使用外部请求idx替代实际样本idx，没有关闭验证、增加GT fallback或改变loss。

修复仅在 `artifacts/launch_bundles/libero_gt_displacement_20260911_r2/code` 内。共享生产代码、r1冻结包、r1失败run和日志均未修改。原GT数据完整复用，不重新提取。

## 公平性

r1/r2配置差异仅 `output_dir`、`wandb.name`。训练seed42、基础初始化、Qwen512、数据、teacher、loss、validity/confidence、global batch80、34720步、每100步验证且每rank8样本全部不变。

所有冻结文件逐个比较，仅trainer.py与输出标识所在的配置文件改变。trainer的AST除 `_to_batched_eval_sample` 外全部一致；模型、dataset、GT reader文件完全相同。r1在首个保存点之前失败，没有可续训checkpoint；r2从同一基础初始化完整重跑，不以r1权重续训。

## CPU测试

**44 passed，0 failed / errors / skipped，22.11秒。** 使用r2冻结代码，无GPU、无4B模型初始化、无新策略rollout。

新增测试涵盖：

- Python/numpy/torch标量与已batch索引的保留、形状与RNG不变。
- 其他验证字段数值不变；非GT样本行为保持原样。
- 真实GT导出数据中首帧、轨迹末帧、数据末帧的端点读取，与训练collation完全相同。
- 验证batch进入真实ImageWAM几何loss装配；3D有效/无效两种情况均有限，并与训练batch结果一致（atol=1e-7）。
- 同样输入经原r1 batch函数可复现缺索引KeyError。
- 原GT标签替换、两侧梯度、有限值与几何字段batch回归。

记录：`artifacts/reports/libero_gt_displacement_training_20260911_r2/cpu_regression.xml`。
源码差异、配置差异和manifest均在同一报告目录。冻结包校验由r2启动脚本实际执行。

## 正式入口

`bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_libero_gt_displacement_34720_8gpu_20260911_r2.sh`

脚本755且bash语法检查通过；拒绝覆盖/自动resume已有r2 run。

输出：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r2`。

仍保留每5000整倍数和最新weight、最新optimizer state，固定最终step034720，不根据验证结果选checkpoint。未提交新模拟器评测或其他方法。

## 八卡正式流程确认

队列ID：`20260911T124530064779Z__libero-gt-eval-index-fixed-34720-r2-20260911__46ab`，GM302-6于12:45:31 UTC接单。

2026-09-11 12:53:06 UTC：第100步完整训练内验证通过，64个样本；val_loss=0.5660、infer_psnr=15.2689、infer_ssim=0.6914、action_l2=0.1477、action_l1=0.2646。

验证后已继续到第110、120步。12:53:53 UTC的第120步训练loss=0.4654，action=0.2898、image=0.1711、geometric=0.0044，grad_norm=6.1482，均有限。该步rank平均计算时间2.372秒；队列仍running。没有再出现缺GT索引错误，也没有为通过而关闭验证。

实际日志：`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r2/logs/train.log`。

本轮停止主动检查，让这一条正式训练继续；没有启动其他方法/seed或新模拟器评测，没有停止或修改其他人的任务。
