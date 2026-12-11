# 四个真机任务 ImageWAM：KPFS 协议依据与提交命令

本轮只准备，未提交 GPU 作业、未连接机器人、未停止或更改 mask/teacher 队列。
400 条方案已按后期更正撤回，`user/checkpoints/lumo_big_basketball/.../18100` 不作为独立参考依据。

## 先恢复昨天已经查到的协议（2026-09-09）

已回查昨天12:55 UTC的原始回答及原文件。昨天的两套依据不能被今天新发现的30轮记录替代：

1. Mycroft实际运行：`/data/mycroft/baseline/openpi/logs/basketball_32/log-0.1.log`，747行附近明确加载 `checkpoints/pi05_astribot_pretrain/pretrain_pi05/30000`，769行记录batch256、每卡32、预算20000步。昨天同时找到倒水20000、叠衣服20000、微波炉30000的独立训练预算。是星尘预训练后单任务微调，不是随机初始化；叠衣服也不能直接当作当前叠毛巾任务。
2. `/data/user/lumo1-sft/config.py`：四个对应配置分别位于638行附近（毛巾）、702行附近（礼物）、766行附近（收笔）、829行附近（篮球）。这些是约400条、50轮、global batch256、constant LR5e-5、chunk32、三相机224、SO3前29维、官方pi05_base初始化的配置证据，不是已完成运行证明。本轮按用户要求不采用400条规模。

Mycroft共同协议的昨天记录为AdamW、LR5e-5、warmup1000后恒定、weight_decay1e-10、BF16、clip1、chunk32，三相机224；每2000步保存。篮球20000只是预算，昨天所见日志止于约15482，不能写成已完成20000。
因此，本次ImageWAM的10轮是沿用自己已跑通设置的首版建议，不是“照抄已有参考协议”；30轮只是以下另一独立记录的曝光轮数参考。两种命令均未执行，尚未收到用户对预算选项的选择。

## 今天补充找到的独立已完成训练记录

目录：`/data/zihengkang/Qwen2.5-VLA-lumo-dev/lumo`。

证据链：

- `lumo_ckpts/lumo_dunk_bs32_lr1e-5/trainer_state.json`：global_step=22751，epoch=29.9749670619，运行记录 num_train_epochs=30。
- `wandb/run-20251231_104746-o74c009z/files/config.yaml`：per_device_train_batch_size=32，accumulation=1，LR=1e-5，cosine_with_min_lr，最低1e-6，warmup300，weight_decay=.1，bf16，seed42，ZeRO3。
- 同目录 `wandb-metadata.json`：8×NVIDIA A800-SXM4-80GB，故 global batch=256。
- `src/data/dataset_config.py`：只有 lumo_dunk 一个任务，组合两个篮球采集根。
- `data/lumo_dunk/20251020_big_basketball_1_s1_10/meta/info.json`：347条、76580帧；另一个 `20251020_big_basketball_s1_10`：551条、117559帧。总898条、194139帧，与当前四任务源清单中的篮球规模相同。
- 训练日志最终 train_runtime=336166.7353秒，约93.38小时；这不是 ImageWAM 的速度。
- 初始化为该目录下 `assets/pnp_dp_new_stage_3/checkpoint-39670`，不是全部网络随机初始化。保存配置 action_dim=29、action_horizon=40，与我们的 S1 34D/16-step 接口不同。

注意配置中的 `num_train_epochs=3` 是被 max_steps 覆盖的参数；实际 trainer_state 和最终日志均为约30轮。不能看到配置默认值就报告3轮。
在本轮扫描范围内，未找到折毛巾、收纳笔、礼物装盒同样完整的已完成独立训练证据；不声称四任务已有统一官方协议，也不拿示例 YAML 当实际训练记录。

## 本次数据与 ImageWAM 设置

不以400条封顶。采用已经暂存的四任务全部轨迹，每任务留50条完整轨迹做离线验证，其余全部训练。
保留历史 validation 轨迹；不足50的任务确定性补足，新增 validation 不取历史 train 轨迹。新训练使用多个采集根，因此是 episode-disjoint，不再声称旧 pilot 的整采集批次隔离。没有按模型结果筛样本。
原数据没有完整成功标签，仍是未人工逐条确认成功的示范集。

|任务|源轨迹|训练/验证轨迹|训练帧|10轮步数|30轮步数|
|---|---:|---:|---:|---:|---:|
|篮球入筐|898|848 / 50|182952|28590|85770|
|叠毛巾|978|928 / 50|266022|41570|124710|
|收纳笔|799|749 / 50|301732|47150|141450|
|礼物装盒|1060|1010 / 50|335836|52480|157440|

步数=ceil(训练帧数/64)×轮数；每帧可作起点，末端窗口不跨episode，padding动作不参与loss。
保留我们上次成功运行的 ImageWAM 设置，而不是移植 Lumo 的模型接口：

- 每个任务独立从 FLUX.2-klein-base-4B/AE 初始化，34D ActionDiT和状态编码新初始化；不加载上次篮球policy，不跨任务续训。
- 8卡，每卡batch8，accumulation1，global batch64；bf16，ZeRO1，seed42。
- action/proprio LR5e-5，video LR1e-5，warmup500，cosine，weight_decay=.01，grad_clip1。
- 三相机保持 head/left/right 顺序，T-layout288×320；16个动作，30Hz，当前状态为统一相对动作anchor；归一化仅用本任务训练集。
- Qwen512；逐轨迹保留真实语言指令，特别是收纳笔的两种指令，不沿用篮球prompt。
- ImageWAM image loss .5、action loss1；不输入、不预测mask，不读取任何2D/3D teacher。不等待mask生成。
- 每10000步保存权重和离线验证，最终步额外保存；保存所有上述权重，完整optimizer/scheduler状态仅保留最新一份。相较pilot的2000步频率，这是为全量四任务控制存储占用，不改变训练loss。
- 10轮是沿用我们pilot的首版预算，不能称为复现参考实现的30轮；30轮选项只对齐数据轮数，也不代表两个不同架构的所有条件相同。

## 平台提交

每条命令是一项独立的8卡作业，不要将四条放进同一个8卡作业并行运行。平台工作目录任意，使用以下绝对路径。

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_imagewam_8gpu_20260910.sh basketball 10 train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_imagewam_8gpu_20260910.sh fold_towel 10 train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_imagewam_8gpu_20260910.sh penholder 10 train
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_imagewam_8gpu_20260910.sh pack_gift 10 train
```

需要30轮时，在首次提交前将第二个参数 `10` 改为 `30`；这是另一个固定scheduler预算，不是训完10轮后随意延长同一run。
把最后的 `train` 改为 `preflight` 是CPU配置/可读性检查，不启动训练。
源代码冻结在 `artifacts/launch_bundles/astribot_four_single_imagewam_20260910_r1/source.tar`；四任务共用代码、各自独立数据/初始化/输出。

输出：`/data/user/mask3dimagewam/runs/astribot-four-single-imagewam-20260910-r1/<task>-e<10或30>-seed42-r1/`。
该新建输出父目录已设为0777，只改这个新目录；用nobody（UID65534）运行完整篮球CPU preflight通过，数据、配置、bundle可读，输出父目录可写。未证明任何未来平台挂载/镜像都必然相同。

默认拒绝覆盖已有run或隐式续训。明确恢复同一任务、同一轮数完整状态的例子：

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_single_imagewam_8gpu_20260910.sh basketball 10 resume /data/user/mask3dimagewam/runs/astribot-four-single-imagewam-20260910-r1/basketball-e10-seed42-r1/checkpoints/state/step_010000
```

## 速度与资源

计时依据是我们已完成的 `runs/astribot-basketball-imagewam-e10-seed42-20260907-r1/logs/train.log`：2026-09-07 06:43:28开始，15:06:32结束，16620步约8小时23分04秒，包含当次初始化/保存/验证，折合1.816秒/步；稳态约1.79秒/步。GM302-6占卡分配的GPU记录为A800-SXM4-80GB。
按同等8×A800、同batch/图像/动作大小外推，不把Lumo的93小时套到ImageWAM上。

|任务|10轮训练线性外推|10轮提交后预算|30轮提交后预算|
|---|---:|---:|---:|
|篮球入筐|14.42h|16–18h|45–50h|
|叠毛巾|20.97h|23–26h|65–71h|
|收纳笔|23.79h|26–29h|74–80h|
|礼物装盒|26.48h|29–32h|82–89h|

预算加入了首次CPU视频缓存、Qwen缓存、共享I/O余量；新四任务没有实跑GPU计时，因此不是完成承诺。
10轮：同一组8卡串行约94–105h；16卡分成两组8卡，合理安排两轮约49–55h（不是一个任务16卡）。30轮串行约266–290h。

节点本地RGB缓存分别约50/72/82/91GiB。默认放在`/tmp`下独立mktemp目录，要求对应本地盘有足够空间；可在平台环境设置 `ASTRIBOT_CACHE_BASE` 指向节点本地大盘。建议每项作业预留110GiB本地盘、至少64GiB主机内存，较稳妥128GiB。缓存不写占卡mask目录；完整预解码在用户提交时执行，本轮未预解码3735条轨迹。节点缓存不会自动清理，路径记录在该run的启动日志；不触碰其他任务缓存。

按上次实际checkpoint大小估算：10轮四任务最终权重+最新完整状态合计约396GiB；保存新state时还会短暂多出约59GiB/同时保存的任务。30轮约682GiB，另加临时保存开销。检查时共享盘只剩约483GiB且其他任务仍在写盘，因此当前空间不支持四个30轮作业全部保留，更不应四路同时大规模写state。提交前需要给训练预留容量或另设存储计划；本轮没有删除历史checkpoint。10轮也须考虑现有mask/其他训练继续占用空间。

## 已完成的轻量检查

- CPU单元测试14项通过，包含原篮球codec、训练配置一致性、整轨迹划分、保留历史验证、收纳笔多指令、末端padding。
- 11个采集根各检查一条真实轨迹：34D SO3、30Hz、动作还原，最大误差约3.81e-6；每根三路视频可读。不是完整数据成功率或真机闭环验证。
- bash语法、Hydra resolved config、非root平台权限路径通过。
- 没有新的GPU smoke、正式训练、3D标定实验或机器人控制；没有修改占卡队列。
