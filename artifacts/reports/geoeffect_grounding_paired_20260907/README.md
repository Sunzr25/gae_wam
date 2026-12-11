# EffectWAM / GeoEffect：Grounding-only 审计与已有日志分析

## 状态

- A：当前实现的单因素数值/梯度审计完成，但正式准备 **BLOCKED**。母实验历史 teacher/loss 源码版本无法认证，历史公共 4B 初始化 hash 未验证，非有限 teacher 值的现有处理也不满足有限 loss 要求。依照用户约束，没有用相近配置替代母实验，没有生成正式 child 配置或可执行训练/评测命令。
- B：真实日志四格表、40 原始任务 cluster bootstrap、exact McNemar、Holm、七轴与 per-task 分解已生成。日志身份配对通过，历史模拟器/终止规则认证 **HOLD**；推断统计仅供共同历史协议成立条件下的探索性参考，不能宣称严格配对认证通过。
- 本轮只新增独立分析脚本、CPU 测试和本目录产物。未修改生产训练/teacher/mask 代码，未启动训练、rollout、GPU 作业，未停止或重启其他任务。

## 阅读入口

- [A 母实验及审计](A_grounding_only/mother_experiment_manifest.md)
- [A 阻塞项](A_grounding_only/risk_blocker_report.md)
- [A 实际 loss 路由](A_grounding_only/loss_code_mapping.md)
- [A CPU 梯度及边界结果](A_grounding_only/gradient_regression_report.json)
- [B 中文完整报告](B_paired_statistics/report_zh.md)
- [B 配对审计与限制](B_paired_statistics/pairing_audit.md)
- [B 英文论文段落](B_paired_statistics/paper_paragraph_en.md)
- [B 统计表](B_paired_statistics/paired_statistics.csv)
- [B 每任务贡献](B_paired_statistics/per_task_contributions.csv)

## CPU 复现（不是训练或模拟器评测命令）

在项目根目录运行；统计脚本拒绝覆盖已有目录。将 `NEW_OUTPUT_DIRECTORY` 替换为新的独立输出目录。

```bash
PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_geoeffect_grounding_paired_20260907.py
PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/geoeffect_grounding_paired_20260907.py --output NEW_OUTPUT_DIRECTORY
```

当前实现 CPU loss 审计脚本：`scripts/analysis/audit_grounding_only_current_code_20260907.py`；报告构建脚本：`scripts/analysis/report_grounding_paired_20260907.py`。后两者会更新本轮目录内的自身报告，不能用来证明历史源码身份。

后续需补齐母实验源码/环境证据，或由用户明确决定是否接受基于当前兼容实现的新对照；这不等于批准启动正式训练。
