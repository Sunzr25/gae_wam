# GeoEffect：原始 LIBERO 与 LIBERO-Plus 正式评测协议

## 目标

在 paper-matched GeoEffect 训练完成后，依次执行：

1. 原始 LIBERO Full40：released ImageWAM 与 GeoEffect 各评测 40 tasks × 25 trials；
2. 官方 LIBERO-Plus：两路各评测全部 10,030 tasks × 1 trial；
3. 分别生成严格配对报告，不将两个 benchmark 的分数混合。

两路推理均实例化 `libero_flux2_klein_4b_base_imagewam`：不输入 mask，不运行
GeoEffect teacher/effect head，不增加推理模块。两路只替换 policy checkpoint，并固定
task、trial、seed 与初始状态。

## LIBERO-Plus 协议

- 官方仓库：`https://github.com/sylvestf/LIBERO-plus.git`
- 固定 commit：`4976dc30028e805ff8094b55501d532c48fec182`
- 四个 suite：`libero_10 / libero_goal / libero_spatial / libero_object`
- task 数：`2519 / 2591 / 2402 / 2518`，合计 `10,030`
- 每 task 一次 rollout，符合官方评测说明
- 七个官方扰动轴：Background、Camera、Language、Light、Layout、Robot、Noise
- 官方 classification id 是 1-based；运行器 task id 是 0-based。协议生成器逐项检查
  `classification[id].name == benchmark_task_map[task_id]` 后才发布任务清单。

冻结产物：

- `artifacts/libero_plus/protocol/full10030_v1/tasks.list`
- `artifacts/libero_plus/protocol/full10030_v1/protocol.json`

## 运行和报告

- 总入口：`scripts/flux2/run_eval_libero_geoeffect_posttrain_original_plus_8gpu.sh`
- 原始 LIBERO：`scripts/flux2/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh`
- LIBERO-Plus：`scripts/flux2/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh`
- Plus 统计器：`scripts/analysis/compare_libero_plus_geoeffect_pair.py`

原始 LIBERO 报告写入 GeoEffect run 的 `evaluation/full40_t0_24/`。Plus 报告写入
`evaluation/libero_plus_full10030/`，包含总体、七扰动轴、难度等级和四 suite 的成功率，
以及 exact-paired wins/losses、McNemar 检验和 task bootstrap 区间。

## 环境隔离

LIBERO-Plus 不覆盖当前 Python 环境中安装的标准 LIBERO。评测进程通过独立的
`PYTHONPATH` 和 `configs/eval/libero_plus_runtime/config.yaml` 加载 Plus checkout；训练和
原始 LIBERO 评测继续使用标准 LIBERO。官方 assets 为 6.40 GB 压缩包，准备脚本是
`scripts/setup/_install_libero_plus_env.sh`。本地只包含两个运行时兼容修补：对 PyTorch 新版
`torch.load` 显式设置 `weights_only=False`，以及在 Plus 相机后缀解析前把 `Path` 转为字符串；
二者不改变任务、初始状态或环境动力学。

该任务远超单卡 30 分钟。全量 Plus 为每路 10,030 次、两路 20,060 次 rollout，必须使用
保留的 8 卡 allocation；中断后按已有 result registry 续跑，不将 partial 结果作为完成结果。

## 当前状态（2026-08-25）

- 10,030-task 协议生成与分类对齐：PASS
- 原始 LIBERO → Plus 双路联合 launcher dry-run：PASS
- Python/Bash 与针对性回归：14 tests PASS
- 官方 assets：完整下载、完整性检查与解压 PASS
- 七扰动轴真实环境 smoke：7/7 PASS（实际创建环境、载入官方初态并执行一步）
- GeoEffect：`34720/34720` 完成，最终 checkpoint 为 `step_034720.pt`
- 8 卡队列：原始 LIBERO 成对评测正在运行；完成后自动进入官方 LIBERO-Plus 全量成对评测
