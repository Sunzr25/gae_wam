# EffectWAM / Grounding-only：LIBERO-Plus 分组评测记录

主文件：`records.csv`，另有同内容 `records.json`。共 1,680 行；来自已有 60,180 次 rollout，不新增评测。

每行 = method × eval_seed × original_suite × original_task_id × perturbation_type。

## 字段与口径

- `method`：EffectWAM（完整 2D+3D）或 Grounding-only。
- `eval_seed`：42、43、44。两种方法都固定 training seed=42、最终 checkpoint step=34,720；不是三个训练 seed。
- `original_suite`：Spatial / Object / Goal / Long；Long 对应 libero_10。
- `original_task_id`：**suite 内 0-based 编号 0–9**，不是 Plus 扰动配置 ID；与 suite 联合标识 40 个原始任务。`original_task_name` 给出原名。
- `perturbation_type`：七轴短名称，下表给出官方名称。
- `successes`、`trials`：该原始任务在该扰动轴下全部配置的成功数、实际总次数；跨难度级别汇总。每个 Plus 配置在各 eval seed 下 trial_ids=[0]。
- `source_id`：连接 source_manifest.json，记录精确结果目录、训练 run、checkpoint 和已有指纹；本轮不读取权重或重新计算大权重 hash。
- `plus_config_to_original_task.csv`：10,030 个 Plus 配置到原始任务/扰动轴的完整映射。

| perturbation_type | 官方名称 | 每方法每 seed trials |
|---|---|---:|
| Background | Background Textures | 1076 |
| Camera | Camera Viewpoints | 1599 |
| Language | Language Instructions | 1537 |
| Light | Light Conditions | 1142 |
| Layout | Objects Layout | 1525 |
| Robot | Robot Initial States | 1550 |
| Sensor | Sensor Noise | 1601 |

## 总数回归

| method | eval_seed | successes | trials | success rate |
|---|---:|---:|---:|---:|
| EffectWAM | 42 | 8152 | 10030 | 81.276% |
| EffectWAM | 43 | 8156 | 10030 | 81.316% |
| EffectWAM | 44 | 8120 | 10030 | 80.957% |
| Grounding-only | 42 | 8064 | 10030 | 80.399% |
| Grounding-only | 43 | 8118 | 10030 | 80.937% |
| Grounding-only | 44 | 8081 | 10030 | 80.568% |

## 来源与限制

- 直接读取逐配置 *_results.json，未从任务边际与扰动轴边际推测交叉计数。所有组加总与此前完整报告的 overall / suite / original_task / axis / axis_suite 一致。
- 本文件是分组计数，不是逐 rollout 配对四格表；不能单凭此表计算 exact McNemar 或判断哪些具体失败被另一方法修复。
- Grounding-only eval44 曾中断，保留原 9,534 条，修复私有 evaluator 的环境构造后补齐剩余 496 条；不是按成功结果择优重试。详见 source_manifest 中 repair_manifest。不能声称全部历史 evaluator 代码字节完全相同。
- 当前校验覆盖日志身份与计数，不新增历史 simulator 二进制或初始 RGB 一致性认证。

## 复现（仅 CPU）

在项目根目录运行，输出目录必须为空或不存在：

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. \
  /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/export_libero_plus_effect_grounding_records_20260924.py \
  --output /path/to/new/output
```

验证见 validation_report.json；只新增独立导出文件，没有修改历史结果、训练或评测配置。
