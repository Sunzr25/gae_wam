# RoboTwin 2D+3D：与实际 ImageWAM 作业对齐的 full50 评测

日期：2026-09-11。范围：只准备独立评测入口、CPU 测试和提速审计；没有启动 GPU 评测，没有修改正在运行的训练、评测或队列。

## 结论与当前门槛

评测代码已准备。对照的是正在运行的 ImageWAM 冻结评测包，而不是工作区中某个近似 YAML。扣除 checkpoint/独立输出路径映射及 Hydra 输出目录时间戳后，clean/random 的 resolved config 差异均为零；复用的 1,607 个源文件逐字节一致。

当前尚不能正式开始：检查时 GeoEffect 仅有 5k/10k/15k weights，固定选择的 `step_030000.pt` 尚未生成。预检返回码 2 对应这个明确门槛，不是权限错误。不会使用 latest/best，不会回退到较早权重，不会自动轮询等待或提交作业。

## 实际实验来源

ImageWAM 实际评测包：

```text
/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910/clean30k-eval-EKjLttKm/evaluation
```

ImageWAM 被评测权重：

```text
/data/user/mask3dimagewam/runs/robotwin-v3-clean-imagewam-30k-8gpu-seed42-20260908-r1/checkpoints/weights/step_030000.pt
```

GeoEffect 训练 run 与未来唯一被评测权重：

```text
/data/user/mask3dimagewam/runs/robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1
/data/user/mask3dimagewam/runs/robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1/checkpoints/weights/step_030000.pt
```

GeoEffect 的 run config 是 V1 2D+3D、双侧 grounding、agreement weight=0.5、总 effect weight=0.02；不是 DirectAlign、2D-only 或 Grounding-only。两者采用相同 unified-v3 clean-only 数据选择。这里仅认证评测协议：不能把此报告解读为两次训练 microbatch 完全相同（ImageWAM 为 48×8、accum=1；GeoEffect 为 12×8、accum=4；global batch 都是 384）。也不能把实际 unified-v3 数据称为另一套 FastWAM v2.1 发布数据。

## 固定评测条件

| 项目 | 两方法共同设置 |
| --- | --- |
| 任务与顺序 | 同一完整 50-task 列表、相同调度顺序 |
| clean | demo_clean；每任务 100 条；合计 5,000 |
| random | demo_randomized；每任务 100 条；合计 5,000 |
| 总量/执行顺序 | 10,000 rollouts；先完成 clean，再开始 random |
| evaluation seed | 42；与 training seed 分开记录 |
| training seed / checkpoint | 各自训练 seed42；固定最终 step30,000 |
| 并行 | 8 GPU，逻辑编号 0–7，每 GPU 同时 1 task |
| 指令 | unseen；保留原始生成与选择逻辑 |
| 候选初始状态 | 从 4,300,000 开始，沿用 expert-solvable 筛选 |
| 超时 | 相同官方逐任务 action-step 上限，不缩短 |
| policy 输入 | RGB/state，compact_288x256，14D action/proprio |
| Qwen | context=128，与本次 RoboTwin 实际 ImageWAM 一致；不是 LIBERO 的 512 协议 |
| 归一化 | 各自 run 的 dataset_stats.json；内容已验证相同 |
| 推理 | action-only，bf16，denoise=10，CFG=1，horizon=16，replan=16 |
| 取图/渲染 | skip_get_obs_within_replan=false，保持每次调用的原行为 |
| 视频/诊断 | 原视频逻辑保留；不额外开启 profiling/teacher diagnostics |
| 失败处理 | expert 阶段拒绝推进候选 seed；通过后 setup/policy 异常传播并停止 worker；timeout 计失败；不补造结果 |

simulator vendor commit：`bf44be51cf5717a5595ce59447f2cf5263d2aa95`。实际冻结代码保留项目的日志、视频和 policy 接入，并非与 upstream 整仓逐字节一致。此处证明的是两方法使用同一实际评测实现，而不是宣称没有任何本地集成改动。

## 部署图与源代码固定

准备器读取 GeoEffect 真实训练 config 和自身 stats，复制后只从部署配置去掉训练期 `model.geometric_effect` 和 processor 中六个 sidecar 加载字段：

```text
mask_sidecar_dir, geometry_sidecar_dir, mask_required,
geometry_required, mask_sidecar_format, sidecar_index_key
```

这不是关闭训练过的 2D+3D 效果：公共 policy 加载的是 GeoEffect 学到的 mot/proprio 权重，训练辅助 head 和 teacher 本来就不参与 action-only 部署。没有改动训练 config 或 checkpoint。真实 checkpoint loader 的 toy CPU 测试确认：公共参数完整加载、数值逐项相等，部署模型无辅助 geometric-effect/Target3D 路径。

15k checkpoint 只做 FakeTensor CPU 元数据检查：训练 effect 配置、14D 维度、公共参数键与 shape 均符合预期。没有运行它的 rollout，也未把它选作正式评测 checkpoint。最终 30k 出现后，准备器重新检查其 step、配置与结构。该检查不等于全量 tensor 数值验收或 GPU OOM 测试。

复用 ImageWAM 原有冻结 `source.tar`，不从持续变动的工作树打包 simulator。原评测包由提交用户私有持有，其他 UID 无法遍历；因此另外发布了只读参考代码/config/stats 副本：

```text
artifacts/launch_bundles/robotwin_geoeffect_full50_eval_20260911/reference
```

`snapshot_receipt.json` 记录来源和 1,607 文件一致性。没有修改原包权限，没有复制原 rollout 输出。新准备器每次验证参考副本与原 bundle、导入 helper 一致。

## 提交入口与输出

仅 CPU 预检（默认模式；当前因最终权重缺失返回 2）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_geoeffect_full50_clean5000_random5000_8gpu_20260911.sh preflight
```

30k 权重完整生成后，用户在平台分配八卡再提交：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_geoeffect_full50_clean5000_random5000_8gpu_20260911.sh eval
```

建议保持与 ImageWAM 同规格的八张 80GB GPU 及相同环境。已准备的 Vulkan userspace runtime 对应驱动 `550.90.07`；若分配节点驱动没有对应包，脚本在 rollout 前报错，不自动替换环境。CPU 检查未覆盖 GPU 显存峰值、所有任务资产实际加载或 CUDA/SAPIEN/cuRobo 运行。

每次产生独立目录：

```text
/data/user/mask3dimagewam/runs/robotwin-geoeffect-full50-eval-20260911/<mode>-<unique>/evaluation
```

其中包含 manifest、clean/random resolved configs、独立源代码副本和 stats；正式运行后才创建 manager 日志与 rollout 输出。结果位置由 manifest 的 `result_dirs` 给出，完成后生成 `summary_clean_random`。

不自动 resume、重试、覆盖旧包或跳过已有结果。同一次提交如果中断，保留其输出，后续恢复规则需要另外明确，不直接混并重复 rollout。

入口 mode=755，参考文件可读，独立输出父目录 mode=1777，各次工作目录归执行用户所有。UID65534 的实际预检已通过源码/配置/归一化/基础模型与 Qwen 文件读取、独立输出写入；最后仅被缺失 30k 权重阻止。不能由此保证任意平台镜像或驱动均兼容。

## 不影响公平性的提速审计

本次未启用任何提速改动，manifest 中 `optimization_changes=[]`。

可考虑的纯 I/O 优化是：将相同的不可变模型/资产缓存到节点本地 SSD，视频和日志先写入独立本地目录再完整回传 KPFS。前提是不减少帧、不跳过取图/渲染、不更改编码和调用顺序，并确认全部输出回传。这样主要改变存储位置，不改变策略/环境算法；但当前未测出 I/O 瓶颈或实际收益，不承诺能显著加速。若比较端到端时间，两方法还必须使用相同 I/O 规则。

不能直接采用的捷径：

- 跳过 replan 中间的 get_obs/render：冻结 `_base_task.py` 的 `get_obs()` 会调用 `_update_render()`；crazy random light 分支消耗 NumPy RNG 并更新灯光/环境光。random 配置允许该分支，rate=0.02。CPU 执行真实函数的测试证实，同 seed 下调用 16 次与 1 次得到不同灯光和后续随机数。因此它不是可无条件等价替换的观测缓存优化。
- 减少 denoise steps、加长 replan、降低分辨率/渲染质量、减少 rollout 或缩短超时：改变策略或任务难度，不用于本轮公平对比。
- 跳过 expert 检查、直接沿用候选 seed、跨任务常驻模型：需要证明 RNG、重置和 admitted scene/instruction 等价，不能仅凭 seed 数值一致认定安全。
- 在同一卡叠加 worker：未验证显存、物理/CPU 竞争和吞吐收益；当前保持一 GPU 一 task。

现有流程已按 GPU 分隔本地 Warp cache，模型按 task 加载而非每条 rollout 重载。当前日志没有分段 timing，且本轮没有在真实八卡评测节点测 GPU 利用率，因此不把慢速直接归因于磁盘或模型推理，也不报告未经测量的加速倍数。建议这一轮保持原状。

## 测试与解释边界

CPU 回归覆盖有效部署 config 对齐、错误方法/预算拒绝、固定30k门槛、15k元数据只读检查、真实 loader 的 toy 权重完整加载、随机光照/RNG 副作用，以及原 runtime/eval loop 一致性。连同原 ImageWAM 评测测试共 26 项。

复现：

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q \
  tests/test_robotwin_geoeffect_full50_eval_20260911.py \
  tests/test_robotwin_imagewam_full50_eval_20260910.py -p no:cacheprovider
```

证据见 `artifacts/reports/robotwin_geoeffect_eval_matched_20260911/`。通过非 root 配置预检的 packet 为 `preflight-gPtbfzGk/evaluation`，只有 CPU 准备产物，没有 simulator rollout。

同协议、相同 evaluation seed 不自动等于严格配对。当前没有冻结 scene manifest；完成后仍须核对每条实际 accepted seed、指令和场景身份。一次固定 training seed 的两个方法 checkpoint，也不能用于估计独立训练 seed 方差。

本轮未启动、停止或修改任何既有训练/评测任务，未向占卡队列新增任务。
