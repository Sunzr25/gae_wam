# ImageWAM / RoboTwin2.0：完整 clean 2,500 + random 25,000 评测准备

> 已被用户澄清后的官方规模方案替代：clean 5,000 + random 5,000，每任务每阶段100次。
> 本文和 r1 包仅保留历史准备记录，旧 bash 入口已更名，不应再按下面的旧命令提交。
> 当前配置、命令和验证见 [官方规模 r2 说明](robotwin_imagewam_full50_clean5000_random5000_eval_20260910.md)。

2026-09-10，仅代码准备、CPU 测试、权限预检。未启动训练、RoboTwin rollout、专家 seed 生成或新 GPU 作业，未修改占卡队列。

## 固定规模与协议

采用用户最终指定的规模，**不是每任务各 100 次**：

| Phase | 模拟器配置 | 任务 | 每任务 rollout | 总 rollout |
|---|---|---:|---:|---:|
| clean | demo_clean | 50 | 50 | 2,500 |
| random | demo_randomized | 50 | 500 | 25,000 |
| 合计 | 两阶段独立保存 | 50 | 550 | 27,500 |

这是 27,500 次新场景闭环策略评测，不是回放训练数据中的同名 27,500 demonstrations。全任务名单固定为 vendored `_eval_step_limit.yml` 的全部 50 项，不采用历史 15-task 子集，不排除负向/难任务。

- evaluation seed=42，单独记录 training seed。
- instruction_type=unseen；保持现有评测器的专家可解场景筛选，候选 scene seed 从 `100000*(1+42)=4,300,000` 开始。
- clean 无随机背景/杂物/灯光/台高；random 使用现有 demo_randomized（背景、杂物、灯光、台高±配置范围等），不改扰动参数。
- 14D action / 14D proprio，Qwen **128**，compact_288x256 三相机布局，action horizon16、replan16、denoise10，text CFG1，bf16。
- 使用对应 checkpoint 自己的 z-score 数据统计；不能把官方 checkpoint 与本地 clean 统计互换。
- action-only deployment；不读取 mask / geometry teacher，不把未来图像或 GT action 输入 policy。
- 一组 8 GPU，每 GPU 同时最多一个任务；先跑全部 clean 并核对完整性，再跑全部 random。
- 保留视频与逐 rollout 记录；skip_get_obs_within_replan=true，与现有 ImageWAM 评测实现一致。
- policy 未在 task-specific step limit 内成功，记失败；worker/策略异常停止本轮，不把缺失记录填成失败或成功。已有评测器会在正式接纳场景前跳过专家失败或初始化失败的候选 seed；不使用成功率决定重试。

尚未建立这 27,500 个场景的预冻结跨方法配对集合；实际 accepted scene seed 和 instruction 写入每条日志。不能仅凭相同 evaluation seed 声称与未来 GeoEffect 严格配对，需要逐条核对或以后显式冻结并重放接受场景。

模拟器为当前项目修改后的 vendored RoboTwin，vendor commit `bf44be51cf5717a5595ce59447f2cf5263d2aa95`；保存完整本地执行代码快照，不声称与该上游 commit 逐字节相同。

## 两个明确的 checkpoint 入口

### 本地 clean 训练的 ImageWAM：clean30k

固定 checkpoint：

`/data/user/mask3dimagewam/runs/robotwin-v3-clean-imagewam-30k-8gpu-seed42-20260908-r1/checkpoints/weights/step_030000.pt`

配置与统计取该 run 的 `config.yaml`、`dataset_stats.json`。这是现有统一 v3 clean-only 50任务/2,500 demonstrations 训练 run，不是官方 all-data released policy。准备时只见 25k 权重，30k 最终权重尚未出现，故 CPU 预检将明确以 exit2 报缺 checkpoint。**不 fallback 到 25k、不自动等待或提交**。

未来该 checkpoint 完成且用户批准后提交：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_imagewam_full50_clean2500_random25000_8gpu_20260910.sh clean30k eval
```

### 官方已下载的 RoboTwin ImageWAM：official

固定 checkpoint：

`/data/user/gae_wam/ImageWAM/checkpoints/imagewam_release/robotwin/flux2_klein_4b/model.pt`

固定 step69,900，使用相邻发布 config 和 dataset_stats。此模型不是本地 clean-only 训练模型，结果会单独标记，不混进 clean30k 表格。

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_imagewam_full50_clean2500_random25000_8gpu_20260910.sh official eval
```

把末尾 `eval` 改成 `preflight` 只做 CPU 检查。**不传参数默认 clean30k preflight，不启动模拟器。** 上述 eval 命令本轮均未执行。

发布 config 内旧 `fastwam.*` 命名空间映射到本项目 `imagewam.*` 实现；保留 model/processor 数值配置。仅本地化模型路径、启用在线 text encoder、清空初始化 ActionDiT 路径（随后加载完整指定 policy checkpoint），设置推理 mask-disabled，并绑定对应 stats。未采用旧通用脚本的 Qwen512 默认值。

## 隔离、权限和输出

- 启动器不 source 共享 `.env.local`，不操作 GPU 队列。
- 输出父目录：`/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910`，仅此新目录设为1777。
- 每次使用新 `PROFILE-MODE-XXXXXXXX/evaluation/`，不覆盖已有结果。每次正式 eval 都是新完整执行，不是自动续评；中途故障需先检查已有结果再决定恢复，避免无意重复已完成 rollout。
- 每次私有解压 src/configs/scripts/experiments/RoboTwin 执行代码；使用本 run 独有的 policy symlink、生成的 task config 和日志。
- 原始 simulator assets / cuRobo 源目录只读复用；不修改共享 policy symlink、原始 checkpoint、源 config、历史结果。
- XDG/HF/Matplotlib/Torch extension/Triton/Numba/Warp cache 使用本地新目录；Warp 按 GPU 隔离。
- 原共享 Vulkan runtime 的父目录为0700。本轮没有修改它，而是复制一份独立可读 runtime（约190MiB）到本次包；支持已有 NVIDIA550.90.07。作业启动按实际节点路径生成私有 ICD JSON，避免 `/data` 与 `/intern` 挂载名差异。若节点 driver 不匹配，明确退出，不自动安装/改驱动。
- CVD 使用平台分配的8个数字 GPU ID；没有设置时按0–7。此入口不支持多机评测或 GPU UUID 字符串。

目录内容：

```text
evaluation/
  manifest.json                   # checkpoint/step、来源、task、协议、命令、结果路径
  assets/source_training_config.yaml
  assets/dataset_stats.json
  clean_resolved.yaml
  random_resolved.yaml
  code/                           # 独立执行快照
    evaluate_results/robotwin/<checkpoint_tag>/clean/<task>/
    evaluate_results/robotwin/<checkpoint_tag>/random/<task>/
  manager_clean.log
  manager_random.log
  summary_clean/                  # clean完整后生成
  summary_clean_random/           # 两阶段都完整后生成
    summary.json
    per_task.csv                  # 100行：每phase的50个任务
    rollouts.csv                  # 27,500行：含scene seed、instruction、success等
```

汇总器逐项核验50任务、50/500记录、episode ID连续、scene seed不重复、成功标签为布尔值、instruction存在、checkpoint/eval seed/phase一致，逐任务成功数必须与 manager summary 相同。clean/random 分开报告，不以 random占绝大多数的混合均值替代它们。

磁盘需容纳27,500段视频和日志，本轮未据少数任务视频大小声称精确空间/耗时预算。预检不代表全部任务已在 CUDA/SAPIEN 中加载成功。

## 本轮验证与剩余限制

- `bash -n` 通过。
- CPU tests：**9 passed**，包括两种 checkpoint/processor 契约、50×50/500计数、旧包名映射、缺失/重复/坏标签拒绝、27,500条合成日志完整汇总。
- UID65534 `official preflight` 通过：私有解压、输出写入、发布权重 step/action/proprio CPU结构检查、stats实例化、Qwen/FLUX/AE读取、真实 Hydra 配置解析。
- UID65534 `clean30k preflight`：配置和统计已准备，唯一已报告阻塞为最终 step30,000.pt 尚未出现；不会用部分训练 checkpoint 凑数。
- 没有创建 SAPIEN renderer、运行 cuRobo规划、构建完整4B GPU模型或做显存实测；全50任务的实际资产加载、渲染和GPU峰值仍需未来正式执行时验证，不能称作已完成GPU验收。

主要文件：

- `scripts/flux2/run_eval_robotwin_imagewam_full50_clean2500_random25000_8gpu_20260910.sh`
- `scripts/analysis/prepare_robotwin_imagewam_full50_eval_20260910.py`
- `scripts/analysis/summarize_robotwin_imagewam_full50_eval_20260910.py`
- `scripts/analysis/package_robotwin_imagewam_full50_eval_20260910.py`
- `tests/test_robotwin_imagewam_full50_eval_20260910.py`
- `artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r1/`
