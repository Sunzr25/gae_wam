# 2026-09-12：独立评测提交入口

本轮仅准备脚本并执行 CPU 检查；没有提交作业、启动模拟器、运行 rollout 或改动旧结果。

## Grounding-only：仅 evaluation seed 44

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_libero_grounding_only_seed44_8gpu_20260912.sh run
```

- 需要单独分配 8 GPU。准备时旧输出属于 root，目录 755、日志/锁文件 644，部分原始结果及调度索引为 600；当时换成非 root 账号无法直接原地续跑。此权限限制已按用户要求于 **2026-09-13** 修复，见下文。
- 固定 training seed 42、checkpoint `libero-geoeffect-grounding-only-e10-lw0p02-seed42-r1/checkpoints/weights/step_034720.pt`；evaluation seed 44，不评 seed42/43。
- 调用已有入口 `run 44 both --resume`，不改变模型、推理协议或冻结 evaluator。
- Standard LIBERO 已重新只读核验：40 tasks、1000 rollouts、981 successes；将复用，不重新评测。
- Plus 原始结果只读核验：388/10030 有效 rollout，剩余 9642；日志最后一次打印为 387，落盘文件比该条日志多 1 条。
- 两个 benchmark 的旧 launch manifest 与当前生成配置、实际 checkpoint 指纹一致。
- Plus 中断后尚无最终 summary，这属于未完成状态；已存在结果没有无效、重复或非预期 task 错误。
- 复用既有 canonical result registry，按 task 身份跳过完成结果；不要与原三 seed 入口同时提交。原任务必须已经退出。
- 脚本默认为 CPU preflight；将命令中的 `run` 改为 `preflight` 可提前检查。通用 preflight 打印的 11030 是两套 benchmark 完整预算，不是实际剩余数量。其历史 `missing_parent_results` 标识不影响继续评 Grounding-only。

### 2026-09-13：跨账号续跑权限修复

入口 bash 原本已是 755，不是入口缺少执行位。此前 CPU 配置预检没有覆盖旧结果读取与续跑写入。实际以 UID65534 检查，首先在复用 Standard 的 600 原始 JSON 上复现了 Permission denied；Plus 的锁、日志和调度文件也缺少跨账号写权限。

确认 seed44 Plus 执行锁空闲后，仅修改本 seed 的必要文件权限：

- Standard / Plus 已完成 rollout JSON 增加其他账号读取权限，未增加文件写权限，未改结果内容。
- Plus 的执行锁、launcher/Hydra 日志、调度文件和运行配置增加跨账号读写权限；其 case、日志、私有 code 顶层及结果目录增加创建文件所需权限。
- 未改冻结源文件内容、checkpoint、launch manifest、评测协议、seed42/43 输出或其他任务权限。私有 code 目录只调整顶层目录和两份运行日志，不递归开放源文件写权限。
- 因平台提交 UID 未固定，权限对本项目这条恢复任务使用跨账号读写，而非只授权某个猜测的 UID。

非 root CPU 实测通过：Standard 完整审计 981/1000，可直接复用；Plus 已有388条成功/失败原始记录可读；943个既有运行文件可追加打开、9个必要目录可创建临时文件、执行锁可获取。打开日志时未写入任何内容，临时测试文件自动清理。入口6项参数转发测试通过。

没有运行 GPU、模拟器或新增 rollout，也没有提交/重启任务。平台使用上方带 `run` 的命令；不要与旧任务并发提交。计算节点自身的 `/tmp/robosuite.log` 若属于不可写的其他账号，仍会由现有启动检查明确报错；本轮没有修改其他节点的 `/tmp` 或环境。

## RoboTwin：2D+3D / GeoEffect V1

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_geoeffect_full50_clean5000_random5000_8gpu_20260911.sh eval
```

- 单独分配 8 GPU；clean 50 tasks × 100 episodes = 5000，随后 random 50 × 100 = 5000。
- 已确认最终 `robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1/checkpoints/weights/step_030000.pt` 存在，训练日志记录 max_steps=30000 完成。
- 实际 final30k CPU preflight 为 ready=true、blockers=[]；冻结源码匹配 1607 文件，clean/random 与实际 ImageWAM 参考评测的归一化 resolved config diff 均为空。
- 无新增推理加速改动；保持 ImageWAM 参考评测的配置和 runtime。平台 GPU 驱动必须有对应的已准备 Vulkan runtime；入口会在启动 rollout 前检查。
- 每次提交创建独立输出：`/data/user/mask3dimagewam/runs/robotwin-geoeffect-full50-eval-20260911/eval-*/evaluation`。不要重复提交期待它自动续跑。
- 本次 CPU 检查记录：`/data/user/mask3dimagewam/runs/robotwin-geoeffect-full50-eval-20260911/preflight-yhmQluxF/evaluation/manifest.json`。

## 测试与权限

两个 bash 入口均为 755，bash 语法检查通过。33 项 CPU 测试通过：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_grounding_only_seed44_launcher_20260912.py \
  tests/test_grounding_only_eval_seeds42_43_44_20260907.py \
  tests/test_robotwin_geoeffect_full50_eval_20260911.py
```

新增内容仅为 seed44 独立薄入口、对应参数转发测试及本文档。未修改训练代码、冻结评测代码、已有结果或其他任务。
