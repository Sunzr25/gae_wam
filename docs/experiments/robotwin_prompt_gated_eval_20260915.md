# RoboTwin Prompt-gated ImageWAM–EffectWAM

这是独立的、事后提出的双 checkpoint 推理系统，不是原 EffectWAM 单模型的新成绩。
本轮只执行 CPU 准备和测试，不启动 GPU、模型推理或 simulator。

## 固定规则

只读实际 episode 的原始英文 instruction。已知 clock/bell/stapler 目标的
click/press/tap 或 push…down 意图路由到 ImageWAM；搬运、抓取、放置、开合、旋转、
混合意图、否定或不明确指令默认 EffectWAM。不能只按物体名判断：move_stapler_pad
仍走 EffectWAM。固定基座不等于无运动：turn_switch 等保留 EffectWAM。

每条 episode 在第一步前决策一次，后续不切换。Clean/Random 完全共用规则；
不读取 task ID、成功标签、GT、场景难度或历史成绩来路由。task ID 只用于日志。
简单英文规则不等于通用语义分类器；无法识别的改写可能回退 EffectWAM。
`instruction_routing_audit.csv` 审查已有 unseen 模板；这属于已知语言的工程覆盖检查，
不是新的独立泛化验证。模板展开的局限在文件中明确记录。

## 与原实验保持一致

- 本地 ImageWAM / 完整 V1 2D+3D，training seed42，各自 final step030000。
- Action-only，BF16，Qwen128，14D qpos/z-score，三相机 compact_288x256。
- action_horizon=16，replan_steps=16，num_inference_steps=10，原始观察/预处理/动作队列。
- Clean 和 Random 各 50 tasks × 100 episodes = 5000，总计 10000。
- evaluation seed42；原 expert-solvable 场景准入、unseen 指令、步数上限和失败规则。
- 不改 mask、teacher、网络结构、输入、采样、controller 或成功判定。

历史 I/E source packet 的可读审计快照和冻结 source.tar 用于新私有代码副本。
trainer、共享 evaluator、历史输出和原运行目录完全不修改。
只替换私有 deployment 的 get_model 入口；原模型构造、动作采样及执行函数保留。

## 模型加载与随机状态

正式 evaluator 原来先构造模型、后生成具体指令。为实现真正的 prompt-only 路由，
此版本延迟到取得首个观测/指令后加载被选模型；不先用 task ID 代选。
一进程只保留一套 policy，不混权重、不混 action chunk、不同时运行两套模型。
同一任务进程跨 episode 可复用同一路模型；换路时释放旧模型，再加载新模型。
额外成本主要是首次或换路时的加载，不是每步双模型推理。

加载保存/恢复 Python、NumPy、Torch CPU 和分配设备的 CUDA RNG；模型构造临时
使用固定 seed42，实际 infer_action 仍使用原 seed42。延迟加载不应额外消耗场景 RNG。
CPU toy RNG 已测试，真实 GPU 的显存、加载、SAPIEN 和整条路由必须用 smoke 检查。
不声称与历史单模型执行逐位相同或历史日志天然严格配对。

## 提交

建议先在平台已分配资源上提交六条技术 smoke（3 tasks × Clean/Random × 1）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_prompt_gated_full50_8gpu_20260915.sh smoke
```

检查加载、路由、仿真执行及结果完整后，再提交完整评测；不根据 smoke 的胜负改规则：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_prompt_gated_full50_8gpu_20260915.sh eval
```

默认或 `preflight` 只做 CPU 准备，不启动评测：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_prompt_gated_full50_8gpu_20260915.sh preflight
```

默认最多使用平台分配的八张卡，每卡一个任务 worker。尊重 CUDA_VISIBLE_DEVICES，
也可显式设 ROBOTWIN_PROMPT_GATE_GPU_IDS 为平台分配的 1–8 个数字设备 ID；
不以 nvidia-smi 空闲判断资源授权。smoke 最多 3 个任务并行，不凑满 8 卡。
程序不包含训练、不安装依赖、不下载权重、不触碰其他作业。

每次提交在 `/data/user/mask3dimagewam/runs/robotwin-prompt-gated-eval-20260915/`
创建独立目录；不覆盖，不自动恢复或重试。
`smoke` 和 `eval` 是不同新运行；六条 smoke 不计入正式 10000 条结果。
如失败，保留日志检查后决定后续操作；不能把异常补成任务失败或无声补种子。

## 结果与比较边界

每任务 `route_decisions.jsonl` 记录原指令、实际 method/checkpoint、加载耗时及推理设置；
原 `episode_end_states.jsonl` 仍由 evaluator 写 success/scene seed/control steps。
汇总时按 episode_idx + instruction + task/phase 对齐并校验，输出
`summary_clean_random/{summary.json,per_task.csv,routed_rollouts.csv}`。
manager 的 ckpt 和目录 tag 是 EffectWAM 容器命名，**不代表每条都加载 EffectWAM**；
实际 checkpoint 必须以 route_decisions 和 routed_rollouts 为准。

历史统计拼接不是门控系统实测；正式结果只用本次真实 rollout。
评测沿用独立 expert 准入与指令采样，不保证与旧 I/E 日志逐条配对。
主表保留原始两模型，本实验另列为 post-hoc prompt-gated two-policy system。
同算力每步只运行一个 policy，但系统用了两套训练权重，不能称单模型公平对照。
不要依据这条实验归因“几何监督机制被证明”，也不要承诺总体成绩一定提高。

## CPU 测试

```bash
cd /data/user/mask3dimagewam/maskimagewam
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q -p no:cacheprovider tests/test_robotwin_prompt_gate_20260915.py
```

入口脚本必须 755，新增源码/文档 644，输出父目录 1777；用 UID65534 的完整 CPU
preflight 验证真实路径可读与输出可写，不修改历史私有目录的权限。
