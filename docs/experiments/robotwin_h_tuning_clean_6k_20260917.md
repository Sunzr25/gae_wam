# RoboTwin H 卡首批调参：独立 6k 筛选，再从基础初始化重训 30k

> 已被用户后续确认的新协议取代：[30k schedule、6k停止](robotwin_h_tuning_sched30k_stop6k_20260917.md)。下文保留为旧运行记录；请使用新文档中带 `sched30k` 的提交入口，不要重交旧名字。

本文件按用户最新澄清执行，取代原计划中“6k 是 30k 前缀、保存 state 晋级续训”的方案。

## 最终确认的规则

- **只用 clean 训练**：50 tasks，2,500 demonstrations，沿用原 2,475 train / 25 val 与 teacher；不走 clean+random 训练路线。
- 首批每个配置都是 **总预算 6,000 steps 的独立完整训练**：完整 6k cosine，warmup=300，`resume=null`、`stop_after_steps=null`。
- 短训评测后选择配置，**从相同基础初始化重新训练完整 30k**：完整 30k cosine，warmup=1,500；不读取 6k policy/optimizer，不是追加 24k。
- 每次只保存该次最终 weights：`save_every=0`、`save_training_state=false`。6k 和 30k 各在独立目录，各仅有自己的一份最终权重；没有 optimizer state，也不会自动清理任何历史文件。
- 不写中间 checkpoint 的代价是中断不能完整续训。6k 的结果只是短预算开发依据，不保证 30k 排名相同。
- 本轮只准备代码与 CPU 预检；不自动训练、不自动评测、不自动选择赢家。

## 优先配置

共同条件：8 张 >=80GB 级别 H GPU；BF16；microbatch12 ×8 ×GAS4=global384；AdamW β=(.9,.95)、WD=.01、clip1；seed42；image/action loss=.5/1；Qwen128；action horizon16；mask 输入/预测关闭；V1 teacher/validity/noise band/detach 不变。

| ID | 角色 | action/base/proprio LR | video LR | head LR | λgeo | agreement | geo ramp（6k / 30k） |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 balanced | 首选候选 | 1e-4 | 3e-5 | 1e-4 | .01 | .5 | 300 / 1500 |
| E2 weakgeo | 更弱几何，测试过约束假设 | 1e-4 | 3e-5 | 1e-4 | .005 | .5 | 300 / 1500 |
| E3 weakagree | 减弱显式 agreement | 1e-4 | 3e-5 | 1e-4 | .01 | .25 | 300 / 1500 |
| I1 matched | E1/E2/E3 的公共 recipe ImageWAM 对照 | 1e-4 | 3e-5 | — | 无几何模块 | — | — |
| E0 reference | 相同 6k 预算的当前方法锚点 | 1e-4 | 1e-4 | 1e-4 | .02 | .5 | 100 / 100 |
| E4 lowlr | 额外卡充足时的保守 LR 候选 | 5e-5 | 1e-5 | 1e-4 | .01 | .5 | 300 / 1500 |

优先顺序：E1/E2/E3 + I1（32 卡并行）；再补 E0（同预算锚点，合计40卡）；E4可选（合计48卡）。若卡少，按同配置分批提交，不改变每组 global batch。

这些不是已经证明最优的参数：E1 同时改视觉 LR、geo 强度和启用速度，定位为高优先级搜索，不冒称单因素机制实验。E2/E3 相对 E1 才是单因素。E4 改整个公共 LR profile，若入选后需另补同 profile 的 ImageWAM 对照。

当前 scheduler 所有组最终到同一个绝对 `base_lr*.01`；LR 比只是峰值比。E1/E2/E3 最终下限1e-6，E4为5e-7，未改 scheduler 实现。

## 平台提交：每条是独立八卡任务，默认只训练到 6k

每条命令必须完整放在同一行，不要把目录和脚本名拆成两行。

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e1_8gpu_20260917.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e2_8gpu_20260917.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e3_8gpu_20260917.sh
```

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_i1_8gpu_20260917.sh
```

同预算原配方锚点 / 可选低 LR：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e0_8gpu_20260917.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e4_8gpu_20260917.sh
```

上面两条也应各提交为独立作业，不是在一台八卡节点上后台同时训练。

只做 CPU 预检示例：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_h_tuning_8gpu_20260917.sh e1_balanced preflight
```

未来选定 E1 后的**独立重训**入口（本轮不执行）：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_h_tuning_8gpu_20260917.sh e1_balanced train30k
```

`preflight30k` 可只验证该独立30k配方。所有入口拒绝覆盖或隐式 resume。

输出父目录：`/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/`。

- 首筛：`<trial>-seed42-6000steps-r1/checkpoints/weights/step_006000.pt`
- 重训：`<trial>-seed42-30000steps-r1/checkpoints/weights/step_030000.pt`
- 每个 run 有原 parent 配置、有效配置 diff、teacher readiness、训练日志、实际 GPU 信息及完成记录。
- 6k/30k 都复用母实验实际冻结的 20260909 source.tar，不混入当前其他 agent 的工作树改动。没有修改 trainer/model/evaluator 公共代码。
- sidecar 仅本地复制复用，不生成 mask/teacher；保留原 empty-cup 低覆盖豁免及无效维度屏蔽，不改变训练窗口。

入口为755；新输出父目录为1777；作业目录由实际提交UID创建。不能承诺任意平台驱动/CUDA镜像都兼容，但不依赖 root 写旧 run 或旧 cache。

## 评测提速：实际审计与已准备的调度工具

历史 manager 日志（100 episodes/task/condition，8卡）：

| 方法 | Clean 墙钟 | Random 墙钟 | Clean worker-slot 占用率 | Random worker-slot 占用率 |
|---|---:|---:|---:|---:|
| ImageWAM | 33.05h | 68.08h | 84.2% | 92.0% |
| EffectWAM | 30.34h | 70.20h | 87.8% | 89.8% |

占用率计算为全部 task 进程时长之和 / (8×该条件墙钟)，**不是 GPU utilization**。原调度已经比较忙，单改任务排序不会自动快数倍。Random 的 open_microwave 单任务曾需26.67–27.43h，是明显长尾。

来源：`artifacts/robotwin_closed_loop_gallery/20260917_r1/source_manifest.json` 指向的两方法正式 packet；读取其 manifest.result_dirs 下 `manager.log`，未修改这些日志。

### 优化顺序

1. **先用开发评测筛选**：所有50 tasks，clean/random各10条，即每模型1,000 episodes。最终入选才跑各100条的完整10,000条。前者是开发指标，不冒称官方完整成绩。少量条数有噪声，不能据此认证1pp收益。
2. **共同场景/指令只筛一次**：复用现有 expert seed manifest 工具，为所有候选共享固定的合法 scene/instruction；policy checkpoint 之间不重复 expert admission。两方法共同使用该协议；它不同于旧历史依赖运行轨迹的 admission，结果单独报告。实际节约比例尚未测量。
3. **clean/random 同时入队**：按 task×condition 动态分配 GPU，无“全体 clean 完成后才开始 random”的全局屏障。长任务优先，phase耗时加权来自历史量级，不改 timeout。
4. **优先跨卡/跨节点扩展**：同一个模型的100个 task-condition jobs可做不重叠分片；8/16/32卡都能分配，无须固定每模型永远8卡。每卡起初1 worker。
5. **再试每卡2 worker**：使用相同固定案例做并发 pilot，比较每小时完成episode数、显存/RAM峰值、错误率。H80GB是否能放下两个policy+Qwen+simulator未实测；两进程不保证两倍吞吐。仅在吞吐确实提高且协议检查通过后用于整组，并对所有方法相同应用。
6. **隔离并限制 CPU/cache**：每worker OMP/BLAS线程1；每GPU-slot独立Warp/Triton/extension cache；独立日志。局部SSD缓存可后续测，不能直接复制可变共享cache并让多作业同时写。

不做：减少denoise、改replan、降低相机分辨率、改success/timeout、跳过中间get_obs/render。原 random 光照可能在get_obs更新并消耗RNG，删调用不是等价提速。也暂不把一条100-episode任务拆成多个短进程：需先核实跨episode推理RNG，否则会改变协议。

### 已新增工具

- `scripts/analysis/prepare_robotwin_h_tuning_eval_20260917.py`：支持本批各独立6k/30k最终ckpt，剥离仅训练使用的teacher/head配置，构造相同 action-only部署；要求事先冻结完整50-task的clean/random场景与指令manifest。
- `scripts/analysis/robotwin_parallel_eval_queue_20260917.py`：CPU plan / 显式 run；复用 packet 中的正式 single evaluator，不重写 policy loop。100个 task-condition job唯一覆盖；跨节点分片不重叠；每卡1或2 worker；异常不伪装成任务失败，不自动重试；仅操作新packet。
- 单次run前写task claim，防止重复启动；技术异常后不再派新任务，让已运行任务正常结束，不取消其他平台任务。

当前尚未产生新6k checkpoint，也未运行 expert 来生成本轮固定manifest，因此**不能声称新评测已实际跑通或已有加速倍数**。这些不阻塞用户先提交训练。H节点还需验证SAPIEN/Vulkan运行环境，能跑CUDA训练不等于渲染环境已就绪；参考 [SAPIEN 官方部署说明](https://github.com/haosulab/SAPIEN#offscreen-rendering-on-a-server)。

准备示例（待上述真实文件可用，路径需替换；本轮不执行）：

```bash
PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/prepare_robotwin_h_tuning_eval_20260917.py --run /path/to/new/6000steps/run --output /path/to/NEW/evaluation --clean-seeds /path/to/frozen/clean.json --random-seeds /path/to/frozen/random.json --episodes 10
```

只生成两节点分片中的第0片计划：

```bash
/data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/robotwin_parallel_eval_queue_20260917.py plan --packet /path/to/NEW/evaluation --output /path/to/NEW/plan_node0 --num-shards 2 --shard-index 0 --gpu-ids 0,1,2,3,4,5,6,7
```

节点1使用相同packet、`--shard-index 1` 和另一个新output。运行时将 `plan` 改为 `run`，先设置正式分配的 `CUDA_VISIBLE_DEVICES`，并沿用已认证的SAPIEN/Vulkan环境。队列不安装驱动或自动猜测渲染runtime；未配置时不要提交run。

## 预算、预检和局限

- 旧EffectWAM吞吐约.17 optimizer steps/s，独立6k约9.8h，30k约49h，仅作旧硬件粗参照。H卡时间要看实际前几百步，不能无测量承诺减半。
- 首批E1/E2/E3/I1共24k训练步；再加E0共30k；每组八卡并行时墙钟由最慢一组决定。后续每个入选配置**另计完整30k**。
- 每次只约8.5GB weights，五组约42.5GB；加日志与落盘临时余量。无每组60GB state，当前715GB剩余空间更宽裕，但并行作业仍各自检查余量。
- 数据需本地约14.8GiB，EffectWAM再复制约5GiB既有teacher sidecars，另留Qwen/cache余量。不要把多个作业的临时staging设成同一可写目录。
- 本轮CPU测试覆盖配置不变量、真实冻结代码的分组LR、6k/30k独立scheduler到各自终点、最终权重保存且不写state、评测分片唯一性与推理参数不变；不等于真实4B模型GPU/OOM/渲染测试。
- 6k短训选择属于探索性开发。最终需共同recipe基线、独立训练seed验证，不能用开发集赢家直接声称论文显著提升。

## 本轮实际验收

- `tests/test_robotwin_h_tuning_20260917.py`：**34 passed**，8.29s，CUDA_VISIBLE_DEVICES为空。
- 7个bash入口语法检查通过，mode均为755。
- UID/GID65534实际完成 E0/E1/E2/E3/E4/I1 的独立6k CPU预检，以及 E1 独立30k CPU预检。没有访问GPU、构建4B模型或启动仿真。
- 已实际输出两节点分片的CPU排队计划，合计100个唯一task-condition jobs、10,000条历史协议episode占位；仅用于验证覆盖和协议转发，不是新6k模型的评测结果，也没有运行其中任何命令。
- 详细路径与限制：`artifacts/reports/robotwin_h_tuning_20260917_r1/validation_report.json`。

复现测试：

```bash
cd /data/user/mask3dimagewam/maskimagewam
env CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_robotwin_h_tuning_20260917.py -p no:cacheprovider
```
